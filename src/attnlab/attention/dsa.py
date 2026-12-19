"""DeepSeek sparse attention (DSA): a learned lightning indexer picks the keys each query reads.

The problem it answered: softmax attention scores every query against every earlier key, so
core attention costs ``O(n^2)`` and decoding reads the whole cache, yet each query puts almost
all of its weight on a handful of keys. Choosing those keys by running the real attention
(:mod:`attnlab.attention.topk`) saves nothing, so DSA adds a much cheaper second scorer, the
*lightning indexer*, that gives every earlier token a score for the current token. Only the
``top_k`` best-scored keys go through the real softmax attention, which drops core attention
to ``O(n * top_k)``.

The cost it introduced: the indexer is still ``O(n^2)`` per layer (cheaper only because it has
few small heads and a ReLU), it adds parameters and a second per-token cache entry, the
decode cache does not shrink (a later query may need any earlier key), and the selection is a
hard choice the language-modelling loss cannot train. The indexer therefore needs a loss of
its own, and a model is normally converted from dense attention in two stages, a short dense
warm-up for the indexer and then sparse training.

Rule, for query ``t`` and every earlier (or equal) token ``s`` with indexer heads
``j = 1..H_I``::

    q^I_{t,j} = rotate(W_qI h_t)   k^I_s = rotate(W_kI h_s)   w_{t,j} = W_w h_t
    I_{t,s}   = sum_j  w_{t,j} * ReLU(q^I_{t,j} . k^I_s)                    (eq. 1)

The query reads the ``top_k`` keys with the largest ``I_{t,s}``, shared by all its attention
heads, and softmax attention runs over them alone (eq. 2). With ``top_k`` or fewer causal keys
every key is read and the result is exactly dense causal attention. The key ``k^I_s`` has no
head index: all indexer heads share one.

Indexer loss (``aux_loss``): ``p_t`` is the main attention's probabilities summed over its
heads and L1-normalised, ``I_t`` the index scores. During the dense warm-up (``set_dense_warmup
(True)``, main attention is dense causal) the loss is ``KL(p_t || softmax(I_t))`` over all
causal keys (eq. 3); afterwards both are restricted to the selected set (eq. 4). The indexer
reads ``x.detach()`` and ``p_t`` is detached, so the indexer is trained by this loss only and
the rest of the layer by the language-modelling loss only.

Which choices are the paper's and which this reference's:

* The paper's: eq. 1 with a ReLU, one key per token shared by the indexer heads, top-k
  selection shared by all query heads, the KL targets of eq. 3 and eq. 4, the detached
  indexer input, the two stages (dense warm-up, then sparse), and an MQA key/value layout
  (set ``cfg.n_kv_heads = 1`` for it; the paper builds DSA on the MQA mode of MLA, this
  reference on plain :class:`~attnlab.attention.mha.MHA` projections).
* This reference's: ``top_k=64``, ``indexer_heads=4`` and ``indexer_dim=32`` are builder
  choices (the report leaves the sizes to its released code). The KL loss is averaged over
  tokens and batch (the paper writes a sum), scaled by ``indexer_loss_weight``. Every
  indexer dimension is rotated by the positional scheme. The indexer runs in float32 or
  better, not FP8. ``p_t`` is the attention probabilities the layer actually used (over the
  selected set in the sparse stage). Ties in the index score go to the earlier key, which
  makes the selection identical in a full forward pass and in cached decoding. The loss is
  computed only in training mode with gradients enabled. The warm-up here does not freeze
  the other weights (the paper trains only the indexer then); ``TrainConfig.
  indexer_warmup_steps`` only switches the main attention to dense causal.
  ``selection_override`` replaces the indexer's choice with a fixed pattern, for tests.
* Not reproduced: kernels. This module builds the full score matrices and masks them, so it
  shows the numerics of the rule and saves no time or memory.

Cache: a :class:`~attnlab.attention.cache.CompositeCache` of the usual growing ``"kv"`` cache
and a key-only ``"index"`` cache holding the rotated ``k^I``, so a decode step scores the new
token against every cached indexer key.

Knowledge-base note: ``knowledge_base/notes/dsa.md``.
Primary source: DeepSeek-AI, "DeepSeek-V3.2-Exp: Boosting Long-Context Efficiency with
DeepSeek Sparse Attention" (technical report); the mechanism is re-published in "DeepSeek-V3.2:
Pushing the Frontier of Open Large Language Models", arXiv:2512.02556.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn

from attnlab.attention.base import MixerConfig
from attnlab.attention.cache import Cache, CompositeCache, KVCache
from attnlab.attention.mha import MHA
from attnlab.attention.registry import register_mixer
from attnlab.positional.base import PositionalScheme


@register_mixer("dsa")
class DSA(MHA):
    """Softmax attention over the keys a lightning indexer selects.

    Args:
        top_k: keys each query reads (builder default 64; the paper uses 2048).
        indexer_heads: ``H_I``, the number of indexer heads.
        indexer_dim: ``d_I``, the indexer head size (even: the positional scheme rotates it).
        indexer_loss_weight: scale of the KL loss reported as ``aux_loss``.
        **mha_kwargs: the options of :class:`~attnlab.attention.mha.MHA` (``sink_logit``,
            ``qk_norm``, ``logit_scale``, ``impl``, and any added later), forwarded as they are.
            ``logit_scale`` also scales the main-attention logits behind the indexer's KL
            target, so the target is the distribution the layer actually softmaxes; the indexer
            itself reads ``x``, not ``W_q``, and ignores it.

    Main attention keeps :class:`~attnlab.attention.mha.MHA`'s projections with
    ``cfg.n_kv_heads`` key/value heads. Positional kinds ``"none"`` and ``"rotary"`` only: the
    indexer scores carry no positional bias.

    Attributes:
        selection_override: bool tensor broadcastable to ``[B, Tq, Tk]``; when set it replaces
            the indexer's top-k (intersected with the causal mask). For tests of the attention
            path, full-sequence calls only.
    """

    accepts = frozenset({"none", "rotary"})

    def __init__(
        self,
        cfg: MixerConfig,
        pos: PositionalScheme,
        layer_idx: int,
        *,
        top_k: int = 64,
        indexer_heads: int = 4,
        indexer_dim: int = 32,
        indexer_loss_weight: float = 1.0,
        **mha_kwargs: Any,
    ) -> None:
        if top_k < 1:
            raise ValueError(f"top_k must be at least 1, got {top_k}")
        if indexer_heads < 1:
            raise ValueError(f"indexer_heads must be at least 1, got {indexer_heads}")
        if indexer_dim < 1:
            raise ValueError(f"indexer_dim must be at least 1, got {indexer_dim}")
        if indexer_loss_weight < 0:
            raise ValueError(f"indexer_loss_weight must be >= 0, got {indexer_loss_weight}")
        super().__init__(cfg, pos, layer_idx, **mha_kwargs)
        self.top_k = top_k
        self.indexer_heads = indexer_heads
        self.indexer_dim = indexer_dim
        self.indexer_loss_weight = indexer_loss_weight
        self.W_qI = nn.Linear(cfg.d_model, indexer_heads * indexer_dim, bias=False)
        self.W_kI = nn.Linear(cfg.d_model, indexer_dim, bias=False)
        self.W_w = nn.Linear(cfg.d_model, indexer_heads, bias=False)
        self.dense_warmup = False
        self.selection_override: Tensor | None = None

    def set_dense_warmup(self, flag: bool) -> None:
        """Dense stage (``True``): main attention is dense causal and the loss is eq. 3."""
        self.dense_warmup = flag

    # --- the lightning indexer -------------------------------------------------------------

    def _project_indexer(self, x: Tensor, positions: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """``q^I [B, H_I, T, d_I]``, ``k^I [B, T, d_I]`` (both rotated), ``w [B, T, H_I]``."""
        B, T, _ = x.shape
        x = x.detach()  # the indexer is trained by its own loss only
        q = self.W_qI(x).view(B, T, self.indexer_heads, self.indexer_dim).transpose(1, 2)
        k = self.W_kI(x)
        w = self.W_w(x)
        q = self.pos.rotate(q, positions)
        k = self.pos.rotate(k[:, None], positions)[:, 0]
        return q, k, w

    @staticmethod
    def _score(q: Tensor, k: Tensor, w: Tensor) -> Tensor:
        """Eq. 1 for every (query, key) pair: ``[B, Tq, Tk]``, in float32 or better."""
        compute = torch.promote_types(q.dtype, torch.float32)
        with torch.autocast(device_type=q.device.type, enabled=False):
            dots = torch.einsum("bhtd,bsd->bhts", q.to(compute), k.to(compute)).relu()
            return torch.einsum("bth,bhts->bts", w.to(compute), dots)

    def index_scores(self, x: Tensor, positions: Tensor) -> Tensor:
        """Eq. 1 for a whole sequence, ``[B, T, T]`` (no causal mask, no cache)."""
        return self._score(*self._project_indexer(x, positions))

    # --- hooks ------------------------------------------------------------------------------

    def _cache_step(
        self, k: Tensor, v: Tensor, positions: Tensor, cache: Cache
    ) -> tuple[Tensor, Tensor, Tensor]:
        assert isinstance(cache, CompositeCache), "DSA needs a CompositeCache"
        out = super()._cache_step(k, v, positions, cache.parts["kv"])
        cache.length = cache.parts["kv"].length
        return out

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
        assert x is not None and q_pos is not None, "DSA needs the layer input and positions"
        iq, ik, w = self._project_indexer(x, q_pos)
        if cache is not None:
            assert isinstance(cache, CompositeCache)
            index_cache = cache.parts["index"]
            assert isinstance(index_cache, KVCache)
            ik, _ = index_cache.append(ik, None)
        scores = self._score(iq, ik, w)  # [B, Tq, Tk]; keeps the graph to the indexer weights

        if self.dense_warmup:
            chosen = mask
        elif self.selection_override is not None:
            chosen = self.selection_override & mask
        else:
            chosen = self._top_k(scores.detach(), mask)
        if self.training and torch.is_grad_enabled():
            self.aux_loss = self._indexer_loss(q, keys, bias, chosen, scores)
        return chosen if chosen.dim() == 2 else chosen[:, None]

    def _top_k(self, scores: Tensor, mask: Tensor) -> Tensor:
        """Bool ``[B, Tq, Tk]``: the ``top_k`` highest-scored allowed keys of each query."""
        masked = scores.masked_fill(~mask, float("-inf"))
        # A stable sort puts equal scores in key order, so ties (the ReLU makes many exact
        # zeros) go to the earlier key whatever the row length: full forward and cached
        # decoding then select the same keys.
        order = masked.sort(dim=-1, descending=True, stable=True).indices
        top = order[..., : min(self.top_k, scores.shape[-1])]
        chosen = torch.zeros_like(masked, dtype=torch.bool).scatter_(-1, top, True)
        return chosen & mask  # with fewer than top_k allowed keys, drop the masked ones again

    def _indexer_loss(
        self, q: Tensor, keys: Tensor, bias: Tensor | None, allowed: Tensor, scores: Tensor
    ) -> Tensor:
        """Mean over batch and tokens of ``KL(p_t || softmax(I_t))`` over the allowed keys.

        ``allowed`` is the causal mask (dense warm-up, eq. 3) or the selected set (eq. 4);
        ``p_t`` is the main attention over it, summed over heads and L1-normalised; with a
        ``sink_logit`` its softmax carries ``exp(sink)`` in every head's denominator, as the
        layer's own softmax does.
        """
        compute = scores.dtype
        allowed3 = allowed.expand_as(scores)
        with torch.no_grad(), torch.autocast(device_type=q.device.type, enabled=False):
            group = q.shape[1] // keys.shape[1]
            logits = q.to(compute) @ keys.repeat_interleave(group, dim=1).to(compute).transpose(
                -1, -2
            )
            logits = logits * self._softmax_scale()  # the scale softmax_attention uses
            if bias is not None:
                logits = logits + bias.to(compute)
            allowed4 = allowed3[:, None]
            logits = logits.masked_fill(~allowed4, torch.finfo(compute).min)
            if self.sink_logit is not None:  # a column of the softmax that holds no value
                sink = self.sink_logit.detach().to(compute).view(1, -1, 1, 1)
                sink = sink.expand(*logits.shape[:-1], 1)
                probs = torch.softmax(torch.cat([logits, sink], dim=-1), dim=-1)[..., :-1]
            else:
                probs = torch.softmax(logits, dim=-1)
            p = (probs * allowed4).sum(dim=1)
            p = p / p.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(compute).tiny)
        log_q = torch.log_softmax(scores.masked_fill(~allowed3, torch.finfo(compute).min), dim=-1)
        log_q = log_q.masked_fill(~allowed3, 0.0)
        log_p = p.clamp_min(torch.finfo(compute).tiny).log()
        kl = (p * (log_p - log_q)).sum(dim=-1)  # [B, Tq]
        return self.indexer_loss_weight * kl.mean()

    # --- cache ------------------------------------------------------------------------------

    def init_cache(self, batch: int, device: torch.device, dtype: torch.dtype) -> CompositeCache:
        return CompositeCache(parts={"kv": KVCache(), "index": KVCache()})

    def cache_bytes(self, context_len: int, dtype: torch.dtype, batch: int = 1) -> int:
        """``(2 * H_kv * d + d_I) * T * B * element size``: keys, values and indexer keys."""
        elsize = torch.empty((), dtype=dtype).element_size()
        per_token = 2 * self.n_kv_heads * self.cfg.head_dim + self.indexer_dim
        return per_token * context_len * batch * elsize
