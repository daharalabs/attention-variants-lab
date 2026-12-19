"""Naive top-k attention: each query reads only its ``k`` highest-scoring causal keys.

The problem it answered: softmax attention spreads probability over every key, yet for most
queries a handful of keys carry nearly all the weight, so most of the ``O(n^2)`` work and the
reads of the whole cache are spent on keys that barely matter. Keeping only the ``k`` largest
scores per query and softmaxing over those (Zhao et al., the "Explicit Sparse Transformer")
concentrates attention on the relevant keys, and is the selection rule that learned-sparsity
mechanisms such as DeepSeek sparse attention later made cheap with a separate indexer.

The cost it introduced, and why this version is called naive: the selection needs the scores
of *all* causal keys, so this reference still computes the full ``O(n^2)`` score matrix (twice:
once to pick the keys, once inside the shared attention) and saves nothing; it shows the
numerics of the rule, not a speed-up. The decode cache is the full KV cache. The top-k pick is
also a hard, non-differentiable choice: gradients flow only through the kept scores.

Rule: for query ``i`` and head ``h``, take the scaled scores ``q_i . k_j / sqrt(d)`` plus any
positional bias over the causal keys ``j <= i``, keep the ``k`` largest and softmax over those
alone. Selection and softmax share one scale, ``logit_scale / sqrt(d)``: without a bias the
ranking would not notice it, but with one (ALiBi, T5) the scale changes which keys win. With
``k`` or fewer causal keys every key is kept, so the result is exactly full causal attention.
Ties are broken by ``torch.topk``.

The selection depends on the scores, so a position-only mask cannot express it. This class
overrides :meth:`~attnlab.attention.mha.MHA._refine_mask`, the hook that runs between the
positional bias and the softmax, and inherits everything else from
:class:`~attnlab.attention.mha.MHA`.

Knowledge-base notes: ``knowledge_base/notes/dsa.md`` (top-k selection at scale; there is no
separate note for the naive rule), ``knowledge_base/notes/sparse-transformer.md``.
Primary source: Zhao et al., "Explicit Sparse Transformer: Concentrated Attention Through
Explicit Selection", arXiv:1912.11637.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from attnlab.attention.base import MixerConfig
from attnlab.attention.cache import Cache
from attnlab.attention.mha import MHA
from attnlab.attention.registry import register_mixer
from attnlab.positional.base import PositionalScheme


@register_mixer("topk")
class TopK(MHA):
    """Causal attention over each query's ``k`` highest-scoring keys.

    Args:
        k: keys kept per query and head (builder default 64). With fewer causal keys all are
            kept.
        **mha_kwargs: the options of :class:`~attnlab.attention.mha.MHA` (``sink_logit``,
            ``qk_norm``, ``logit_scale``, ``impl``, and any added later), forwarded as they are.

    Uses ``cfg.n_kv_heads`` key/value heads and the full KV cache.
    """

    def __init__(
        self,
        cfg: MixerConfig,
        pos: PositionalScheme,
        layer_idx: int,
        *,
        k: int = 64,
        **mha_kwargs: Any,
    ) -> None:
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
        super().__init__(cfg, pos, layer_idx, **mha_kwargs)
        self.k = k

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
        # x, q_pos and cache are for selections with parameters of their own; this one is
        # computed from the scores alone.
        # The pick is a hard, non-differentiable choice, so no autograd graph is built for it.
        with torch.no_grad(), torch.autocast(device_type=q.device.type, enabled=False):
            compute = torch.promote_types(q.dtype, torch.float32)
            group = q.shape[1] // keys.shape[1]
            scores = q.to(compute) @ keys.repeat_interleave(group, dim=1).to(compute).transpose(
                -1, -2
            )
            # The scale softmax_attention uses, logit_scale included: with a positional bias
            # the ranking depends on it, so selecting with another scale picks the wrong keys.
            scores = scores * (self.logit_scale * q.shape[-1] ** -0.5)
            if bias is not None:
                scores = scores + bias.to(compute)
            scores = scores.masked_fill(~mask, torch.finfo(compute).min)
            top = scores.topk(min(self.k, scores.shape[-1]), dim=-1).indices
        selected = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top, True)
        # With fewer than k allowed keys the top-k also picked masked ones; drop them again.
        return selected & mask
