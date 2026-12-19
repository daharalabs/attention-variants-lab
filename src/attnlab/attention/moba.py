"""MoBA (mixture of block attention): each query reads the few key blocks a cheap gate picks.

The problem it answered: softmax attention scores every query against every earlier key, so
long-context training and prefill cost ``O(n^2)``, yet most of that weight lands on a small part
of the context. Sparse patterns that fix the pattern in advance (sliding window, sinks) bake in a
strong bias. MoBA wants a pattern the model learns instead: it borrows the top-k gate of a
mixture of experts and lets the *blocks of keys* play the experts, with no new parameters, and
the same model can run with full attention by setting ``top_k`` high.

The cost it introduced: the gate scores every block for every query (``O(n * n / block_size)``,
which grows with the number of blocks), the score of a block is only the inner product of the
query with the block's mean-pooled key, a coarse proxy for how much the block matters, and
the decode cache does not shrink, because a later query may select any earlier block and the
gate needs every key to pool. The block pick is a hard choice, so gradients flow only through
the attention over the selected keys, never through the gate.

Rule, for a query ``q`` at position ``t`` in block ``b(t) = t // block_size`` and every block
``i`` of keys, per query head (keys are the head's key/value group's)::

    s_i = <q, mean_pool(K[block i])>                          (eq. 6)
    s_i = -inf   for blocks after the query's own             (future, p. 4)
    s_i = +inf   for the query's own block                    (always selected, p. 4)

The query reads the ``top_k`` blocks with the largest ``s_i`` and runs softmax attention over
the union of their keys, intersected with the causal mask (eq. 2 and 4); inside its own
(partly future) block that is the usual causal mask. Which choices are the paper's and which
this reference's:

* The paper's: the mean-pooled gate, top-k over blocks, the own block always selected and
  attended causally, ``-inf`` for future blocks, no extra parameters.
* This reference's: the own block counts toward ``top_k`` (so ``top_k = 1`` is attention
  inside each block alone and a query with at most ``top_k`` causal blocks reads all of its
  causal keys: the result is exactly dense causal attention). Gate scores use the rotated
  keys, as an implementation that pools the keys it caches does, and are the plain inner
  product of eq. 6, with no ``head_dim ** -0.5`` or ``logit_scale``: the pick is a ranking,
  which a positive scale cannot change. Ties go to the earlier block, so a full forward pass
  and cached decoding choose the same blocks. Defaults ``block_size=64`` and ``top_k=3``
  are this lab's choices, scaled to its 1,024-token context (the paper's scaling-law models use
  block 512 and top-3 at 8K). ``selection_override`` replaces the gate with a fixed block
  pattern, for tests.
* Not reproduced: the varlen FlashAttention kernels and the online-softmax merge of
  Algorithm 1 (p. 5). This module builds the full score matrices and masks them, so it shows
  the numerics of the rule and saves no time or memory. The layer-wise hybrid with full
  attention (p. 8) is a schedule over mixers, built from this one and ``gqa``.

Positional kinds ``"none"`` and ``"rotary"`` only: the gate carries no score bias. Cache: the
ordinary growing KV cache of :class:`~attnlab.attention.mha.MHA`.

Knowledge-base note: ``knowledge_base/notes/moba.md``.
Primary source: Lu et al., "MoBA: Mixture of Block Attention for Long-Context LLMs",
arXiv:2502.13189.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from attnlab.attention.base import MixerConfig
from attnlab.attention.cache import Cache
from attnlab.attention.mha import MHA
from attnlab.attention.registry import register_mixer
from attnlab.positional.base import PositionalScheme


@register_mixer("moba")
class MoBA(MHA):
    """Softmax attention over the ``top_k`` key blocks a mean-pooled gate selects.

    Args:
        block_size: keys per block.
        top_k: blocks each query reads, its own included (builder default 3).
        **mha_kwargs: the options of :class:`~attnlab.attention.mha.MHA` (``sink_logit``,
            ``qk_norm``, ``logit_scale``, ``impl``, and any added later), forwarded as they are.

    Uses ``cfg.n_kv_heads`` key/value heads and the full KV cache.

    Attributes:
        selection_override: bool tensor broadcastable to ``[B, H, Tq, n_blocks]``; when set it
            replaces the gate's top-k (still intersected with the causal mask). For tests of
            the attention path, full-sequence calls only.
    """

    accepts = frozenset({"none", "rotary"})

    def __init__(
        self,
        cfg: MixerConfig,
        pos: PositionalScheme,
        layer_idx: int,
        *,
        block_size: int = 64,
        top_k: int = 3,
        **mha_kwargs: Any,
    ) -> None:
        if block_size < 1:
            raise ValueError(f"block_size must be at least 1, got {block_size}")
        if top_k < 1:
            raise ValueError(f"top_k must be at least 1, got {top_k}")
        super().__init__(cfg, pos, layer_idx, **mha_kwargs)
        self.block_size = block_size
        self.top_k = top_k
        self.selection_override: Tensor | None = None

    def gate_scores(self, q: Tensor, keys: Tensor, q_pos: Tensor) -> Tensor:
        """Eq. 6 for every query and block: ``[B, H, Tq, n_blocks]``, float32 or better.

        ``q [B, H, Tq, d]`` and ``keys [B, H_kv, Tk, d]`` are the rotated tensors (key ``j`` is
        at position ``j``), ``q_pos [Tq]`` the query positions. Future blocks are ``-inf`` and
        the query's own block ``+inf``; the last block may be partial, and is pooled over the
        keys it has (only its own queries ever use that score, as ``+inf``).

        The gate is a pure ranking of blocks per query, so the ``logit_scale`` option (a positive
        factor on the softmax logits) cannot change which blocks it picks and is not applied here.
        """
        bs = self.block_size
        B, H_kv, Tk, d = keys.shape
        n_blocks = -(-Tk // bs)
        pad = n_blocks * bs - Tk
        with torch.autocast(device_type=q.device.type, enabled=False):
            compute = torch.promote_types(q.dtype, torch.float32)
            padded = F.pad(keys.to(compute), (0, 0, 0, pad))
            sums = padded.view(B, H_kv, n_blocks, bs, d).sum(dim=3)
            counts = torch.full((n_blocks, 1), float(bs), dtype=compute, device=keys.device)
            counts[-1] = bs - pad
            pooled = (sums / counts).repeat_interleave(q.shape[1] // H_kv, dim=1)
            scores = q.to(compute) @ pooled.transpose(-1, -2)
        own = (q_pos // bs)[:, None]  # [Tq, 1]
        block = torch.arange(n_blocks, device=q.device)[None, :]
        return scores.masked_fill(block > own, float("-inf")).masked_fill(
            block == own, float("inf")
        )

    def _refine_mask(
        self,
        q: Tensor,
        keys: Tensor,
        bias: Tensor | None,
        mask: Tensor,
        *,
        x: Tensor | None = None,
        q_pos: Tensor | None = None,
        cache: Cache | None = None,
    ) -> Tensor:
        assert q_pos is not None, "MoBA needs the query positions"
        bs = self.block_size
        with torch.no_grad():
            scores = self.gate_scores(q, keys, q_pos)
            n_blocks = scores.shape[-1]
            if self.selection_override is not None:
                chosen = self.selection_override.to(device=q.device, dtype=torch.bool)
            else:
                # A stable sort puts equal scores in block order, so ties go to the earlier
                # block whatever the number of blocks: full forward and cached decoding agree.
                order = scores.sort(dim=-1, descending=True, stable=True).indices
                top = order[..., : min(self.top_k, n_blocks)]
                chosen = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top, True)
            # With fewer than top_k causal blocks the top-k also took future ones (-inf):
            # they hold only masked keys, so the intersection with the causal mask drops them.
            key_block = torch.arange(keys.shape[-2], device=q.device) // bs
            return chosen[..., key_block] & mask
