"""Native sparse attention (NSA): compressed, selected and window branches mixed by a gate.

The problem it answered: sparse-attention schemes of the time sped up inference only. They
were applied to a model trained dense, read tokens one by one (which GPU kernels dislike) and
gave training no speed-up, so the model never learned to use the sparse pattern. NSA trains
the sparsity from the start and works on contiguous blocks. For each query it builds three
small key/value sets, attends to each, and mixes the three results with a learned gate:

* **compressed** (``cmp``): blocks of ``l`` keys, taken every ``d`` tokens (``d`` divides ``l``,
  so blocks overlap), each squeezed into one key and one value by a small learned map: a
  coarse view of the whole past;
* **selected** (``slc``): the raw tokens of the ``n`` selection blocks (``l'`` tokens each)
  that the compressed attention scored highest: fine detail where it matters;
* **window** (``win``): the last ``w`` tokens, so the other two branches are not shortcut by
  local patterns.

The cost it introduced: three branches with their own keys and values, a gate, a compression
map and a custom kernel to make the block reads fast. Decoding still keeps every key and value
(the saving is memory traffic, not cache size), the selection is a hard top-n that gradients
cannot pass through (the compressed branch is what teaches the scores), and the published
results come from a single 27B-parameter mixture-of-experts model.

Rule, for query ``q_t`` and branch ``c`` in ``{cmp, slc, win}``::

    o_t = sum_c  g_t^c * Attn(q_t, K~_c, V~_c)                              (eq. 5)
    g_t = sigmoid(W_g x_t)    one value per head and branch
    K~_cmp = { phi(k_{i d : i d + l}) : i d + l - 1 <= t }                  (eq. 7)
    p_cmp  = softmax(q_t . K~_cmp / sqrt(head_dim))                         (eq. 8)
    p_slc[j] = sum of p_cmp[i] over compressed blocks i overlapping selection block j
    p_slc'   = sum of p_slc over the query heads of a KV group              (eq. 10)
    I_t = the n selection blocks with the highest p_slc'                    (eq. 11)

Every query head of a KV group reads the same selected blocks (the group-summed scores), so
a decode step loads each block once per group. Empty key sets (a query before the first
complete compressed block) give a zero branch output instead of NaN.

Which choices are the paper's and which this reference's:

* The paper's: the three branches with independent keys and values, the sigmoid gate (eq. 5),
  overlapping compression blocks with a learned map and intra-block position encoding, block
  scores taken from the compressed attention (eq. 8), the group-shared selection (eq. 10),
  a forced initial block and local blocks, a window branch.
* Eq. 9 (how compressed scores become selection-block scores) is **not** followed as printed.
  The prose says the scores are derived "according to their spatial relationship"; the
  printed index ``(l'/d) j - m - n`` runs backwards from the start of selection block ``j``
  and reaches negative indices for ``j = 0``, so it does not name the compressed blocks that
  cover block ``j``. This reference implements the prose: ``p_slc[j]`` is the **sum** of
  ``p_cmp[i]`` over every compressed block ``i`` whose token span ``[i d, i d + l)`` overlaps
  the span ``[j l', (j + 1) l')`` of selection block ``j``. It equals ``p_cmp`` when
  ``l = l' = d``, as the paper states. The paper also assumes ``l <= l'``; the overlap rule
  does not need it.
* This reference's: ``phi`` is a learned ``[l, head_dim]`` position embedding (initialised to
  zero) added to each block of rotated keys (values), flattened and passed through one
  ``Linear(l * head_dim, head_dim)``, one such map for keys and another for values, shared by
  all heads (the paper's MLP is not specified further). Scores use the usual ``1 / sqrt(d)``
  scale. The gate is a single linear layer and a sigmoid. Defaults ``16 / 8 / 32 / 8 / 128``
  for ``l / d / l' / n / w`` are the paper's ``32 / 16 / 64 / 16 / 512`` scaled down for this
  lab's 1,024-token context (``configs/base_30m.yaml``): the window by 1/4, the other four
  sizes by 1/2. The forced blocks are block 0, the block holding ``t`` and the
  block holding ``t - l'`` (the paper's "initial block and two local blocks"); when
  ``n_select`` is smaller than their number the earliest forced blocks win the slots (ties go
  to the lower block index everywhere, so a full pass and cached decoding choose alike).
* Not reproduced: the Triton kernel. This module builds full score matrices and masks them,
  so it shows the numerics of the rule and saves no time or memory. Compressed keys are
  recomputed from the cached branch keys on every call.

Cache: a :class:`~attnlab.attention.cache.CompositeCache` of ``"cmp"`` and ``"slc"`` growing
KV caches and a ``"win"`` ring buffer, each holding that branch's rotated keys and values.

Why a mixer of its own and not an :class:`~attnlab.attention.mha.MHA` subclass: MHA's hooks
narrow the mask of *one* softmax over *one* set of keys. NSA runs three softmaxes over three
different sets of keys and values (one of them built by a learned map) and mixes the results,
so forcing it through the mask hooks would hide the structure that is the point of the
mechanism. It reuses :func:`~attnlab.attention.core.softmax_attention` and
:func:`~attnlab.attention.core.build_mask` instead.

Knowledge-base note: ``knowledge_base/notes/nsa.md``.
Primary source: Yuan et al., "Native Sparse Attention: Hardware-Aligned and Natively Trainable
Sparse Attention", arXiv:2502.11089.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from attnlab.attention.base import Mixer, MixerConfig
from attnlab.attention.cache import Cache, CompositeCache, KVCache, RingKVCache
from attnlab.attention.core import build_mask, softmax_attention
from attnlab.attention.registry import register_mixer
from attnlab.positional.base import PositionalScheme


def selection_scores(
    p_cmp: Tensor,
    *,
    compress_block: int,
    compress_stride: int,
    select_block: int,
    n_select_blocks: int,
) -> Tensor:
    """Selection-block scores from compressed-block scores: ``[..., n_cmp] -> [..., n_blocks]``.

    ``p_slc[j]`` is the sum of ``p_cmp[i]`` over the compressed blocks ``i`` whose token span
    ``[i * stride, i * stride + block)`` overlaps the span of selection block ``j``,
    ``[j * select_block, (j + 1) * select_block)``. See the module docstring for how this
    relates to the paper's eq. 9.
    """
    n_cmp = p_cmp.shape[-1]
    start = torch.arange(n_cmp, device=p_cmp.device) * compress_stride
    sel = torch.arange(n_select_blocks, device=p_cmp.device)
    overlap = (start[:, None] < (sel[None, :] + 1) * select_block) & (
        start[:, None] + compress_block > sel[None, :] * select_block
    )
    return p_cmp @ overlap.to(p_cmp.dtype)


@dataclass
class NSAParts:
    """What one NSA call computed, before the gate mixes it (for tests and inspection).

    ``cmp``, ``slc``, ``win``: branch outputs ``[B, H, T, d]``. ``gates``: ``[B, H, T, 3]`` in
    the order cmp, slc, win. ``p_cmp``: detached compressed-block attention ``[B, H, T, n_cmp]``.
    ``selected``: bool ``[B, H_kv, T, n_select_blocks]``, the blocks each query reads (one set
    per KV group).
    """

    cmp: Tensor
    slc: Tensor
    win: Tensor
    gates: Tensor
    p_cmp: Tensor
    selected: Tensor


@register_mixer("nsa")
class NSA(Mixer):
    """Native sparse attention with ``cfg.n_kv_heads`` key/value heads per branch.

    Args:
        compress_block: ``l``, tokens per compressed block.
        compress_stride: ``d``, tokens between block starts; divides ``l`` and ``l'``.
        select_block: ``l'``, tokens per selection block.
        n_select: ``n``, selection blocks per query (forced blocks included).
        window: ``w``, tokens of the window branch (the query included).

    Positional kinds ``"none"`` and ``"rotary"``. Positions are absolute token indices and, as
    everywhere in the lab, a call without a cache starts at position 0.

    Attributes:
        selection_override: bool tensor broadcastable to ``[B, H_kv, Tq, n_select_blocks]``;
            when set it replaces the top-n choice (blocks starting after the query stay
            excluded). For tests of the attention path, full-sequence calls only.
    """

    accepts = frozenset({"none", "rotary"})
    cache_kind = "kv"

    def __init__(
        self,
        cfg: MixerConfig,
        pos: PositionalScheme,
        layer_idx: int,
        *,
        compress_block: int = 16,
        compress_stride: int = 8,
        select_block: int = 32,
        n_select: int = 8,
        window: int = 128,
    ) -> None:
        super().__init__(cfg, pos, layer_idx)
        for name, value in (
            ("compress_block", compress_block),
            ("compress_stride", compress_stride),
            ("select_block", select_block),
            ("n_select", n_select),
            ("window", window),
        ):
            if value < 1:
                raise ValueError(f"{name} must be at least 1, got {value}")
        if compress_block % compress_stride or select_block % compress_stride:
            raise ValueError(
                f"compress_stride={compress_stride} must divide compress_block="
                f"{compress_block} and select_block={select_block}"
            )
        if cfg.n_heads % cfg.n_kv_heads != 0:
            raise ValueError(
                f"n_heads={cfg.n_heads} must be a multiple of n_kv_heads={cfg.n_kv_heads}"
            )
        self.compress_block = compress_block
        self.compress_stride = compress_stride
        self.select_block = select_block
        self.n_select = n_select
        self.window = window
        self.n_kv_heads = cfg.n_kv_heads
        d, n_kv = cfg.head_dim, cfg.n_kv_heads
        self.W_q = nn.Linear(cfg.d_model, cfg.n_heads * d, bias=False)
        # Independent keys and values per branch, so a branch cannot shortcut another.
        self.W_k_cmp = nn.Linear(cfg.d_model, n_kv * d, bias=False)
        self.W_v_cmp = nn.Linear(cfg.d_model, n_kv * d, bias=False)
        self.W_k_slc = nn.Linear(cfg.d_model, n_kv * d, bias=False)
        self.W_v_slc = nn.Linear(cfg.d_model, n_kv * d, bias=False)
        self.W_k_win = nn.Linear(cfg.d_model, n_kv * d, bias=False)
        self.W_v_win = nn.Linear(cfg.d_model, n_kv * d, bias=False)
        # The compression map phi, one for keys and one for values.
        self.cmp_pos_k = nn.Parameter(torch.zeros(compress_block, d))
        self.cmp_pos_v = nn.Parameter(torch.zeros(compress_block, d))
        self.phi_k = nn.Linear(compress_block * d, d, bias=False)
        self.phi_v = nn.Linear(compress_block * d, d, bias=False)
        self.W_g = nn.Linear(cfg.d_model, cfg.n_heads * 3, bias=False)
        self.W_o = nn.Linear(cfg.n_heads * d, cfg.d_model, bias=False)
        self.selection_override: Tensor | None = None

    # --- branches ---------------------------------------------------------------------------

    def _heads(self, lin: nn.Linear, x: Tensor, n_heads: int) -> Tensor:
        B, T, _ = x.shape
        return lin(x).view(B, T, n_heads, self.cfg.head_dim).transpose(1, 2)

    def _compress(self, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        """Compressed keys and values ``[B, H_kv, n_cmp, d]`` of every complete block."""
        n_tokens = k.shape[-2]
        blk, stride = self.compress_block, self.compress_stride
        n_cmp = (n_tokens - blk) // stride + 1 if n_tokens >= blk else 0
        starts = torch.arange(n_cmp, device=k.device)[:, None] * stride
        idx = starts + torch.arange(blk, device=k.device)
        # k[:, :, idx] is [B, H_kv, n_cmp, l, d]: the keys of each block, in order.
        ck = self.phi_k((k[:, :, idx] + self.cmp_pos_k).flatten(-2))
        cv = self.phi_v((v[:, :, idx] + self.cmp_pos_v).flatten(-2))
        return ck, cv

    def _select(self, p_slc: Tensor, q_idx: Tensor) -> Tensor:
        """Bool ``[B, H_kv, Tq, n_blocks]``: the ``n_select`` blocks each query reads.

        ``p_slc [B, H_kv, Tq, n_blocks]`` are the group-summed block scores. Block 0, the
        block holding the query and the block holding ``t - l'`` are forced; blocks that start
        after the query are excluded. A stable sort sends ties to the lower block index.
        """
        l_sel = self.select_block
        n_blocks = p_slc.shape[-1]
        block = torch.arange(n_blocks, device=p_slc.device)[None, :]  # [1, n_blocks]
        t = q_idx[:, None]  # [Tq, 1]
        eligible = block * l_sel <= t  # [Tq, n_blocks]
        forced = (
            (block == 0) | (block == t // l_sel) | ((block == (t - l_sel) // l_sel) & (t >= l_sel))
        )
        if self.selection_override is not None:
            chosen = torch.broadcast_to(self.selection_override, p_slc.shape)
            return chosen & eligible
        score = p_slc.masked_fill(forced, float("inf")).masked_fill(~eligible, float("-inf"))
        order = score.sort(dim=-1, descending=True, stable=True).indices[..., : self.n_select]
        picked = torch.zeros_like(p_slc, dtype=torch.bool).scatter_(-1, order, True)
        return picked & eligible

    def branch_outputs(self, x: Tensor, positions: Tensor, cache: Cache | None = None) -> NSAParts:
        """Run the three attention branches and the gate (the paper's eq. 5 before the sum)."""
        B, T, _ = x.shape
        H, Hkv = self.cfg.n_heads, self.n_kv_heads
        group = H // Hkv
        q = self.pos.rotate(self._heads(self.W_q, x, H), positions)
        k_cmp = self.pos.rotate(self._heads(self.W_k_cmp, x, Hkv), positions)
        v_cmp = self._heads(self.W_v_cmp, x, Hkv)
        k_slc = self.pos.rotate(self._heads(self.W_k_slc, x, Hkv), positions)
        v_slc = self._heads(self.W_v_slc, x, Hkv)
        k_win = self.pos.rotate(self._heads(self.W_k_win, x, Hkv), positions)
        v_win = self._heads(self.W_v_win, x, Hkv)

        if cache is None:
            kc, vc, ks, vs, kw, vw, win_pos = k_cmp, v_cmp, k_slc, v_slc, k_win, v_win, positions
        else:
            assert isinstance(cache, CompositeCache), "NSA needs a CompositeCache"
            cmp_cache, slc_cache, win_cache = (
                cache.parts["cmp"],
                cache.parts["slc"],
                cache.parts["win"],
            )
            assert isinstance(cmp_cache, KVCache) and isinstance(slc_cache, KVCache)
            assert isinstance(win_cache, RingKVCache)
            kc, vc_ = cmp_cache.append(k_cmp, v_cmp)
            ks, vs_ = slc_cache.append(k_slc, v_slc)
            kw, vw_, win_pos = win_cache.append(k_win, v_win)
            assert vc_ is not None and vs_ is not None and vw_ is not None
            vc, vs, vw = vc_, vs_, vw_
            cache.length = cmp_cache.length
        n_keys = kc.shape[-2]
        key_idx = torch.arange(n_keys, device=x.device)
        causal = build_mask(positions, key_idx)  # [Tq, n_keys]

        # Compressed branch: a block is visible once its last token is.
        ck, cv = self._compress(kc, vc)
        n_cmp = ck.shape[-2]
        if n_cmp == 0:
            o_cmp = torch.zeros_like(q)
            p_cmp = q.new_zeros(B, H, T, 0)
        else:
            block_end = torch.arange(n_cmp, device=x.device) * self.compress_stride
            visible = (block_end + self.compress_block - 1)[None, :] <= positions[:, None]
            o_cmp, p_cmp = softmax_attention(q, ck, cv, mask=visible, return_weights=True)

        # Selected branch: block scores from the compressed attention, summed over the group.
        n_blocks = math.ceil(n_keys / self.select_block)
        compute = torch.promote_types(q.dtype, torch.float32)
        with torch.no_grad():
            p_slc = selection_scores(
                p_cmp.detach().to(compute),
                compress_block=self.compress_block,
                compress_stride=self.compress_stride,
                select_block=self.select_block,
                n_select_blocks=n_blocks,
            )
            p_group = p_slc.view(B, Hkv, group, T, n_blocks).sum(dim=2)
            selected = self._select(p_group, positions)
        block_of_key = key_idx // self.select_block
        token_mask = selected[..., block_of_key] & causal  # [B, H_kv, Tq, n_keys]
        o_slc = softmax_attention(q, ks, vs, mask=token_mask.repeat_interleave(group, dim=1))

        # Window branch: the last w tokens.
        o_win = softmax_attention(
            q, kw, vw, mask=build_mask(positions, win_pos, window=self.window)
        )

        gates = torch.sigmoid(self.W_g(x)).view(B, T, H, 3).transpose(1, 2)
        return NSAParts(
            cmp=o_cmp, slc=o_slc, win=o_win, gates=gates, p_cmp=p_cmp.detach(), selected=selected
        )

    def forward(
        self, x: Tensor, positions: Tensor, cache: Cache | None = None
    ) -> tuple[Tensor, Cache | None]:
        self.aux_loss = None
        B, T, _ = x.shape
        parts = self.branch_outputs(x, positions, cache)
        g = parts.gates
        out = g[..., 0:1] * parts.cmp + g[..., 1:2] * parts.slc + g[..., 2:3] * parts.win
        return self.W_o(out.transpose(1, 2).reshape(B, T, -1)), cache

    # --- cache ------------------------------------------------------------------------------

    def init_cache(self, batch: int, device: torch.device, dtype: torch.dtype) -> CompositeCache:
        return CompositeCache(
            parts={"cmp": KVCache(), "slc": KVCache(), "win": RingKVCache(self.window)}
        )

    def cache_bytes(self, context_len: int, dtype: torch.dtype, batch: int = 1) -> int:
        """``2 * H_kv * d * (2 * T + min(T, w)) * B * element size``.

        Full key/value caches for the compressed and selected branches (compressed keys are
        recomputed from the first in this reference) and a ring buffer for the window.
        """
        elsize = torch.empty((), dtype=dtype).element_size()
        held = 2 * context_len + min(context_len, self.window)
        return 2 * self.n_kv_heads * self.cfg.head_dim * held * batch * elsize
