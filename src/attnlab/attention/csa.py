"""DeepSeek-V4 compressed sparse attention (CSA), a reduced reference.

The problem it answered: at a context of a million tokens two costs dominate even after DSA
(:mod:`attnlab.attention.dsa`). The cache still holds one key/value pair per token, and the
lightning indexer still scores every earlier token. CSA attacks both at once. It first
squeezes the keys and values of every ``m`` tokens into **one** entry (so the cache and the
indexer's work shrink by ``1 / m``), then runs DSA-style top-``k`` selection over those
compressed entries, and adds a short window of uncompressed recent tokens, because a query
cannot read the entry that its own, still incomplete, block would form.

The cost it introduced: much more machinery than DSA (two learned compressors, an indexer, a
window, a sink, a shared key/value head with a rotation on its output, and a cache that keeps
four different things), compression loses token-level detail, selection can miss the one
entry that matters, and the evidence is the authors' own very large runs. The paper gives the
indexer no loss of its own (see below), so this reference adds one.

The equations, in the paper's numbering (arXiv:2606.19348, pdf pages 10-13)::

    C^a = H W^aKV, C^b = H W^bKV, Z^a = H W^aZ, Z^b = H W^bZ              (eqs. 9, 10)
    [S^a_{mi:m(i+1)-1} ; S^b_{m(i-1):mi-1}]
        = Softmax_row([Z^a_{mi:m(i+1)-1} + B^a ; Z^b_{m(i-1):mi-1} + B^b])  (eq. 11)
    C^Comp_i = sum_j S^a_j * C^a_j  +  sum_j S^b_j * C^b_j                  (eq. 12)
    c^Q_t = h_t W^DQ        q^I_t = c^Q_t W^IUQ        w^I_t = h_t W_w     (eqs. 13, 14, 15)
    I_{t,s} = sum_h w^I_{t,h} ReLU(q^I_{t,h} . K^IComp_s)                   (eq. 16)
    C^SprsComp_t = { C^Comp_s : I_{t,s} in Top-k(I_{t,:}) }                 (eq. 17)
    q_t = c^Q_t W^UQ     o_{t,i} = CoreAttn(q_{t,i}, K = V = C^SprsComp_t)  (eqs. 18, 19)
    s_{h,i,j} = exp(z_{h,i,j}) / (sum_k exp(z_{h,i,k}) + exp(z'_h))         (eq. 27)

"Each ``C^Comp_i`` is derived from ``2m`` KV entries, but the indexes of ``C^b`` used for
``C^Comp_i`` and the indexes of ``C^a`` used for ``C^Comp_{i-1}`` are overlapped" (p. 10): entry
``i`` mixes the ``m`` tokens of its own block (stream ``a``) and the ``m`` tokens of the block
before (stream ``b``), through one softmax per channel over those ``2m`` rows. For ``i = 0``
the stream-``b`` logits are ``-inf`` and its values ``0`` (p. 10), so entry 0 is a softmax over
its own block alone. The paper's p. 12-13 extras are an RMSNorm "on each head of the queries
and the only head of the compressed KV entries", partial RoPE on the last 64 dimensions of
queries and entries plus "RoPE with position -i on the last 64 dimensions of each o_{t,i}", a
sliding-window branch of ``n_win`` uncompressed entries "used along with the compressed KV
entries", and the learned sink logit of eq. 27.

Which choices are the paper's and which this reference's:

* The paper's: the two-stream overlapping compressor with learned positional biases
  (eqs. 9-12), one compressor for the entries and another, of width ``c_I``, for the indexer
  keys (p. 10), the low-rank query latent shared by the indexer and the attention (eqs. 13,
  18), the ReLU-scored indexer with per-head weights (eqs. 15, 16), top-``k`` selection
  shared by every query head (eq. 17), one shared key/value head (multi-query attention, key
  = value = entry), RMSNorm on queries and compressed entries, partial RoPE with the
  inverse rotation on the output, the sliding-window branch, the sink logit (eq. 27),
  ``m = 4`` (V4-Flash, p. 24).
* This reference's: the window entries are projected from the input by a separate ``W_KV``
  (the paper does not say how they are made) and normalised by the same ``kv_norm`` as the
  compressed entries (the paper names the norm for the compressed entries only). The sizes
  ``indexer_heads = 4``, ``indexer_dim = 32``, ``top_k = 16`` and ``window = 64`` are the
  Flash values (64, 128, 512, 128) scaled down for this lab's 1,024-token context
  (``configs/base_30m.yaml``); the
  entry width is ``c = cfg.head_dim``, the query latent ``2 * c`` (the paper's 1024 =
  2 * 512), the rotated slice ``rope_dim = 2 * max(1, c // 16)`` (the paper's 64 of 512).
  The window and the compressed entries share **one** softmax (plus the sink in the
  denominator); the paper describes the window as an extra branch whose entries are used
  "along with" the compressed ones and does not say how the two are merged. Entry ``i`` is
  readable by query ``t`` only for ``i < floor(t / m)`` (eq. 16), that is from ``t >= m * (i + 1)``,
  the token after the block that forms it; the query's own block is covered by the window.
  A compressed entry's RoPE position is the position of its last token, ``m * (i + 1) - 1``
  (the paper does not say). Ties in the index score go to the earlier entry, so a full pass
  and cached decoding select alike. The indexer runs in float32 or better, not FP4.
  ``selection_override`` replaces the indexer's choice with a fixed pattern, for tests.
* **The indexer loss is this reference's, not the paper's.** The paper describes no training
  signal for the indexer, and a top-``k`` choice passes no gradient to it, so left alone the
  indexer would never learn. The reference follows DSA's sparse-stage loss (DSA eq. 4,
  :mod:`attnlab.attention.dsa`): the indexer reads ``c^Q.detach()`` and ``x.detach()``, and
  ``aux_loss = indexer_loss_weight * mean_t KL(p_t || softmax(I_t))`` with both restricted to
  the selected entries, ``p_t`` the main attention's mass on them summed over heads,
  L1-normalised and detached. The mean runs over every token and batch element; a token with
  no selected entry (before the first readable entry) contributes zero. The loss is computed
  only in training mode with gradients enabled.
* Not reproduced, by design: **FP8 / FP4 storage** (mixed-precision entries and the FP4
  indexer, p. 13), the **grouped output projection** (p. 11; a single ``W_o`` projects all
  heads), and **HCA**, the paper's heavily compressed sibling (``m' = 128``, no overlap, no
  selection, eqs. 20-26), which the paper interleaves with CSA. HCA is not built here: it
  has no selector, so it is a different mechanism and not part of this lab's list. Kernels
  are not reproduced either: this module builds the full score matrices and masks them, so it
  shows the numerics of the rule and saves no time or memory.

Cache: a :class:`~attnlab.attention.cache.CompositeCache` of ``"comp"`` (the normalised,
rotated entries), ``"icomp"`` (the indexer keys), ``"win"`` (a ring of the last ``window``
raw entries) and ``"pending"`` (the last ``2m - 1`` input rows, enough to form the next
entry when its block completes). Entries are final once built, so a decode step appends at
most one entry to each of the first two.

Why a mixer of its own and not an :class:`~attnlab.attention.mha.MHA` subclass: MHA's hooks
narrow the mask of one softmax over keys and values that its own ``W_k`` and ``W_v``
project from every token. CSA's keys and values are built by a learned compressor, are one
shared head and are the same tensor, and the cache holds compressed entries, not per-token
keys. ``cfg.n_kv_heads`` does not apply (the key/value head count is one). It reuses
:func:`~attnlab.attention.core.softmax_attention` and
:func:`~attnlab.attention.core.build_mask`.

Knowledge-base note: ``knowledge_base/notes/deepseek-v4-csa.md``.
Primary source: DeepSeek-AI, "DeepSeek-V4: Towards Highly Efficient Million-Token Context
Intelligence", arXiv:2606.19348.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from attnlab.attention.base import Mixer, MixerConfig
from attnlab.attention.cache import Cache, CompositeCache, KVCache, RingKVCache
from attnlab.attention.core import build_mask, softmax_attention
from attnlab.attention.registry import register_mixer
from attnlab.positional.base import PositionalScheme


class Compressor(nn.Module):
    """Eqs. 9-12: one entry of width ``width`` for every complete block of ``m`` tokens.

    Entry ``i`` softmaxes, per channel, over ``2m`` rows: the ``m`` stream-``a`` rows of its
    own block (tokens ``m*i .. m*(i+1)-1``) and the ``m`` stream-``b`` rows of the block
    before, each row's logit being its ``Z`` plus the learned bias ``B``; the weights then mix
    the matching ``C`` rows. Entry 0 has no block before it: its stream-``b`` logits are
    ``-inf`` and its values ``0``.

    Args:
        d_model: input width.
        width: entry width (``c`` for key/value entries, ``c_I`` for indexer keys).
        m: tokens per block.
    """

    def __init__(self, d_model: int, width: int, m: int) -> None:
        super().__init__()
        self.m = m
        self.width = width
        self.W_aKV = nn.Linear(d_model, width, bias=False)
        self.W_bKV = nn.Linear(d_model, width, bias=False)
        self.W_aZ = nn.Linear(d_model, width, bias=False)
        self.W_bZ = nn.Linear(d_model, width, bias=False)
        self.B_a = nn.Parameter(torch.zeros(m, width))
        self.B_b = nn.Parameter(torch.zeros(m, width))

    def forward(self, x: Tensor, *, start: int = 0, first: int = 0) -> Tensor:
        """Entries ``first ..`` for every block completed inside ``x``: ``[B, n, width]``.

        ``x [B, N, d_model]`` holds the tokens ``start .. start + N - 1`` of one sequence.
        It must reach back to the first token the entry ``first`` reads, ``m * (first - 1)``
        (or token 0). A full sequence is ``start = first = 0``; a cached call passes the held
        rows followed by the new chunk and the number of entries already built.
        """
        B, N, _ = x.shape
        m = self.m
        n_total = (start + N) // m
        if n_total <= first:
            return x.new_zeros(B, 0, self.width)
        if start > max(m * (first - 1), 0):
            raise ValueError(
                f"x starts at token {start}, but entry {first} reads from token {m * (first - 1)}"
            )
        entry = torch.arange(first, n_total, device=x.device)
        tok_a = entry[:, None] * m + torch.arange(m, device=x.device)  # [n, m] absolute tokens
        tok_b = tok_a - m  # the block before; negative for entry 0
        valid = torch.cat([torch.ones_like(tok_a, dtype=torch.bool), tok_b >= 0], dim=1)
        ia = tok_a - start
        ib = (tok_b - start).clamp_min(0)  # padded rows read row 0 and are masked below

        compute = torch.promote_types(x.dtype, torch.float32)
        logits = torch.cat([self.W_aZ(x)[:, ia] + self.B_a, self.W_bZ(x)[:, ib] + self.B_b], dim=2)
        values = torch.cat([self.W_aKV(x)[:, ia], self.W_bKV(x)[:, ib]], dim=2)  # [B, n, 2m, w]
        keep = valid[None, :, :, None]
        logits = logits.to(compute).masked_fill(~keep, float("-inf"))
        weights = torch.softmax(logits, dim=2)  # per channel, over the 2m rows (eq. 11)
        out = (weights * values.to(compute) * keep).sum(dim=2)  # eq. 12
        return out.to(x.dtype)


@register_mixer("csa")
class CSA(Mixer):
    """Compressed sparse attention: one shared key/value head over selected entries + window.

    Args:
        compress_ratio: ``m``, tokens per compressed entry (the paper's V4 value).
        indexer_heads: ``n^I_h``, indexer query heads.
        indexer_dim: ``c_I``, the indexer head and key width.
        top_k: compressed entries each query reads (fewer if fewer are readable).
        window: ``n_win``, raw recent tokens each query reads (itself included).
        indexer_loss_weight: scale of the KL loss reported as ``aux_loss``.

    The entry width is ``c = cfg.head_dim`` and ``cfg.n_kv_heads`` is not used. Positional
    kinds ``"none"`` and ``"rotary"`` (partial RoPE on the last ``rope_dim`` dimensions).
    Positions are absolute token indices and, as everywhere in the lab, a call without a
    cache starts at position 0.

    Attributes:
        selection_override: bool tensor broadcastable to ``[B, Tq, n_entries]``; when set it
            replaces the top-k choice (entries not yet readable stay excluded). For tests of
            the attention path, full-sequence calls only.
    """

    accepts = frozenset({"none", "rotary"})
    cache_kind = "kv"

    def __init__(
        self,
        cfg: MixerConfig,
        pos: PositionalScheme,
        layer_idx: int,
        *,
        compress_ratio: int = 4,
        indexer_heads: int = 4,
        indexer_dim: int = 32,
        top_k: int = 16,
        window: int = 64,
        indexer_loss_weight: float = 1.0,
    ) -> None:
        for name, value in (
            ("compress_ratio", compress_ratio),
            ("indexer_heads", indexer_heads),
            ("indexer_dim", indexer_dim),
            ("top_k", top_k),
            ("window", window),
        ):
            if value < 1:
                raise ValueError(f"{name} must be at least 1, got {value}")
        if indexer_loss_weight < 0:
            raise ValueError(f"indexer_loss_weight must be >= 0, got {indexer_loss_weight}")
        c = cfg.head_dim
        rope_dim = 2 * max(1, c // 16)
        if rope_dim > c:
            raise ValueError(f"head_dim={c} is too small for a rotated slice of {rope_dim}")
        super().__init__(cfg, pos, layer_idx)
        self.m = compress_ratio
        self.indexer_heads = indexer_heads
        self.indexer_dim = indexer_dim
        self.top_k = top_k
        self.window = window
        self.indexer_loss_weight = indexer_loss_weight
        self.rope_dim = rope_dim
        self.q_latent_dim = 2 * c

        d, H = cfg.d_model, cfg.n_heads
        # Queries: a latent shared with the indexer (eq. 13), then the heads (eq. 18).
        self.W_DQ = nn.Linear(d, self.q_latent_dim, bias=False)
        self.W_UQ = nn.Linear(self.q_latent_dim, H * c, bias=False)
        self.q_norm = nn.RMSNorm(c, eps=1e-6)
        # Keys and values: the single shared head, compressed entries and raw window entries.
        self.kv_comp = Compressor(d, c, compress_ratio)
        self.W_KV = nn.Linear(d, c, bias=False)
        self.kv_norm = nn.RMSNorm(c, eps=1e-6)
        self.sink_logit = nn.Parameter(torch.zeros(H))  # z'_h of eq. 27
        # Indexer (eqs. 14-16).
        self.idx_comp = Compressor(d, indexer_dim, compress_ratio)
        self.W_IUQ = nn.Linear(self.q_latent_dim, indexer_heads * indexer_dim, bias=False)
        self.W_w = nn.Linear(d, indexer_heads, bias=False)
        self.W_o = nn.Linear(H * c, d, bias=False)
        self.selection_override: Tensor | None = None

    # --- helpers ------------------------------------------------------------------------------

    def _rope(self, t: Tensor, positions: Tensor, *, inverse: bool = False) -> Tensor:
        """Partial RoPE: rotate only the last ``rope_dim`` dimensions of ``t [..., T, c]``."""
        r = self.rope_dim
        tail = self.pos.rotate(t[..., -r:], positions, inverse=inverse)
        return torch.cat([t[..., :-r], tail], dim=-1)

    def _entries(self, comp: Tensor, first: int) -> Tensor:
        """Final key/value entries ``[B, 1, n, c]``: RMSNorm, then RoPE at the last token."""
        comp = comp[:, None]
        if comp.shape[-2] == 0:
            return comp
        entry = torch.arange(first, first + comp.shape[-2], device=comp.device)
        return self._rope(self.kv_norm(comp), (entry + 1) * self.m - 1)

    def _score(self, cq: Tensor, x: Tensor, ik: Tensor) -> Tensor:
        """Eq. 16 for every (token, entry) pair: ``[B, T, n]``, in float32 or better.

        ``cq [B, T, 2c]`` and ``x [B, T, d]`` are detached here: the indexer is trained by
        its own loss only. ``ik [B, n, c_I]`` are the indexer keys.
        """
        B, T, _ = x.shape
        q = self.W_IUQ(cq.detach()).view(B, T, self.indexer_heads, self.indexer_dim)
        w = self.W_w(x.detach())
        compute = torch.promote_types(q.dtype, torch.float32)
        with torch.autocast(device_type=q.device.type, enabled=False):
            dots = torch.einsum("bthd,bsd->bhts", q.to(compute), ik.to(compute)).relu()
            return torch.einsum("bth,bhts->bts", w.to(compute), dots)

    def index_scores(self, x: Tensor, positions: Tensor) -> Tensor:
        """Eq. 16 for a whole sequence, ``[B, T, T // m]`` (no visibility mask, no cache)."""
        ik = self.idx_comp(x.detach())
        return self._score(self.W_DQ(x), x, ik)

    def _select(self, scores: Tensor, visible: Tensor) -> Tensor:
        """Bool ``[B, T, n]``: the ``top_k`` best-scored visible entries of each token (eq. 17)."""
        if self.selection_override is not None:
            return torch.broadcast_to(self.selection_override, scores.shape) & visible
        n = scores.shape[-1]
        masked = scores.detach().masked_fill(~visible, float("-inf"))
        # A stable sort puts equal scores in entry order, so ties go to the earlier entry
        # whatever the row length: a full pass and cached decoding select the same entries.
        order = masked.sort(dim=-1, descending=True, stable=True).indices[..., : min(self.top_k, n)]
        chosen = torch.zeros_like(masked, dtype=torch.bool).scatter_(-1, order, True)
        return chosen & visible  # with fewer than top_k visible entries, drop the masked ones

    def _indexer_loss(self, scores: Tensor, chosen: Tensor, weights: Tensor) -> Tensor:
        """Mean over batch and tokens of ``KL(p_t || softmax(I_t))`` over the selected entries.

        ``weights [B, H, Tq, n_entries + n_window]`` are the main attention's probabilities;
        ``p_t`` is their mass on the selected entries summed over heads and L1-normalised.
        """
        n = scores.shape[-1]
        compute = scores.dtype
        with torch.no_grad():
            p = (weights[..., :n].to(compute).sum(dim=1)) * chosen
            p = p / p.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(compute).tiny)
        log_q = torch.log_softmax(scores.masked_fill(~chosen, torch.finfo(compute).min), dim=-1)
        log_q = log_q.masked_fill(~chosen, 0.0)
        log_p = p.clamp_min(torch.finfo(compute).tiny).log()
        kl = (p * (log_p - log_q)).sum(dim=-1)  # [B, Tq]; zero where nothing is selected
        return self.indexer_loss_weight * kl.mean()

    # --- forward ------------------------------------------------------------------------------

    def forward(
        self, x: Tensor, positions: Tensor, cache: Cache | None = None
    ) -> tuple[Tensor, Cache | None]:
        self.aux_loss = None
        B, T, _ = x.shape
        H, c, m = self.cfg.n_heads, self.cfg.head_dim, self.m

        cq = self.W_DQ(x)  # c^Q, shared by the indexer and the attention (eq. 13)
        q = self.W_UQ(cq).view(B, T, H, c).transpose(1, 2)
        q = self._rope(self.q_norm(q), positions)
        raw = self._rope(self.kv_norm(self.W_KV(x))[:, None], positions)  # window entries

        if cache is None:
            comp_all = self._entries(self.kv_comp(x), 0)
            ik = self.idx_comp(x.detach())
            win_k, win_pos = raw, positions
        else:
            assert isinstance(cache, CompositeCache), "CSA needs a CompositeCache"
            comp_c, icomp_c, win_c, pend = (
                cache.parts[k] for k in ("comp", "icomp", "win", "pending")
            )
            assert isinstance(comp_c, KVCache) and isinstance(icomp_c, KVCache)
            assert isinstance(win_c, RingKVCache) and isinstance(pend, KVCache)
            first = comp_c.length  # entries built so far
            # The rows an entry still to be built reads: the held ones, then this chunk.
            rows, _ = pend.append(x, None)
            start = pend.length - rows.shape[-2]
            comp_new = self._entries(self.kv_comp(rows, start=start, first=first), first)
            ik_new = self.idx_comp(rows.detach(), start=start, first=first)
            # Only the last 2m - 1 rows can be needed again. Clone: a slice would keep the whole
            # prefill buffer alive and make nbytes() under-report what the cache really holds.
            pend.k = rows[:, -(2 * m - 1) :].clone()
            comp_all, _ = comp_c.append(comp_new, None)
            ik_all, _ = icomp_c.append(ik_new[:, None], None)
            ik = ik_all[:, 0]
            win_k, _, win_pos = win_c.append(raw, None)
            cache.length = pend.length
        n_all = comp_all.shape[-2]

        # Eq. 16: entry i is readable by query t when i < floor(t / m), i.e. m * (i + 1) <= t.
        entry_end = (torch.arange(n_all, device=x.device) + 1) * m
        visible = entry_end[None, :] <= positions[:, None]  # [Tq, n]
        scores = self._score(cq, x, ik)  # [B, Tq, n]
        chosen = self._select(scores, visible[None].expand(B, -1, -1))

        keys = torch.cat([comp_all, win_k], dim=-2)  # one shared head, key = value
        window = build_mask(positions, win_pos, window=self.window)  # [Tq, n_window]
        mask = torch.cat([chosen, window[None].expand(B, -1, -1)], dim=-1)[:, None]
        want_loss = self.training and torch.is_grad_enabled() and n_all > 0
        if want_loss:
            o, weights = softmax_attention(
                q, keys, keys, mask=mask, sink_logit=self.sink_logit, return_weights=True
            )
            self.aux_loss = self._indexer_loss(scores, chosen, weights)
        else:
            o = softmax_attention(q, keys, keys, mask=mask, sink_logit=self.sink_logit)
        # The entries carry their own absolute positions, so the output does too; rotating it
        # back by the query position leaves only the relative part (p. 13).
        o = self._rope(o, positions, inverse=True)
        return self.W_o(o.transpose(1, 2).reshape(B, T, H * c)), cache

    # --- cache --------------------------------------------------------------------------------

    def init_cache(self, batch: int, device: torch.device, dtype: torch.dtype) -> CompositeCache:
        return CompositeCache(
            parts={
                "comp": KVCache(),
                "icomp": KVCache(),
                "win": RingKVCache(self.window),
                "pending": KVCache(),
            }
        )

    def cache_bytes(self, context_len: int, dtype: torch.dtype, batch: int = 1) -> int:
        """``(floor(T/m) * (c + c_I) + min(T, window) * c + min(T, 2m - 1) * d_model) * B * size``.

        Compressed entries and indexer keys, the raw window ring, and the input rows held to
        build the next entry.
        """
        elsize = torch.empty((), dtype=dtype).element_size()
        c, T = self.cfg.head_dim, context_len
        elements = (
            (T // self.m) * (c + self.indexer_dim)
            + min(T, self.window) * c
            + min(T, 2 * self.m - 1) * self.cfg.d_model
        )
        return elements * batch * elsize
