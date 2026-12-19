"""Multi-head latent attention (MLA): cache one small latent per token instead of keys and values.

The problem it answered: decoding re-reads every cached key and value, so a long context makes
inference bound by the size of the KV cache. Multi-query and grouped-query attention shrink the
cache by sharing key/value heads, but they pay for it in quality. MLA keeps every head distinct
and instead *compresses* the token: a down-projection ``W_DKV`` squeezes ``x`` into a latent
``c_kv`` of ``d_c`` numbers, and per-head up-projections ``W_UK`` and ``W_UV`` rebuild that
head's keys and values from it. Only ``c_kv`` is cached.

Two details make this work at inference:

* *Absorption.* A score is ``q . k = q . (W_UK c) = (W_UK^T q) . c``, so ``W_UK`` can be folded
  into the query and the keys never need rebuilding; likewise ``W_UV`` is applied once to the
  attention-weighted sum of latents instead of to every value. Decoding then attends over the
  cached latents directly, as multi-query attention with ``(d_c + d_R)``-wide keys and
  ``d_c``-wide values. The saving is in the cache, not in this reference's temporaries:
  ``softmax_attention`` expands the shared head to ``H`` heads, so a fused kernel is what
  removes that copy.
* *Decoupled rotary key.* RoPE puts a position-dependent rotation between ``q`` and ``k``,
  which would sit between ``W_UK^T`` and the latent and stop the fold. So a small extra key
  ``k_rope`` of ``d_R`` numbers, shared by all heads and carrying the rotation, is concatenated
  to each head's content key (and a per-head ``q_rope`` to the query). The cache holds
  ``c_kv`` and the already-rotated ``k_rope``: ``(d_c + d_R)`` numbers per token per layer.

The cost it introduced: more projections (a query bottleneck as well), an extra RMSNorm on each
latent, a second small rotary path, and an absorbed decode path that is a different code path
from training, so it needs its own equivalence test. Training compute is not reduced:
the naive path used here for full sequences materialises every head's keys and values.

This module keeps both paths readable. The forward pass builds keys and values explicitly
(``absorb=False``, and whenever there is no cache); with a cache and ``absorb=True`` it attends
in latent space. With no positional rotation (``nope``) the rotary pair is simply left
unrotated, the position-free MLA that hybrid models use for their global layers.

Knowledge-base note: ``knowledge_base/notes/mla.md``.
Primary source: DeepSeek-AI, "DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts
Language Model", arXiv:2405.04434 (Eqs. 9-19, restated in Appendix C as Eqs. 37-47; the RMSNorm
on each latent is from the model hyper-parameters, Section 3.1.2, p. 12).
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from attnlab.attention.base import Mixer, MixerConfig
from attnlab.attention.cache import Cache, LatentCache
from attnlab.attention.core import build_mask, softmax_attention
from attnlab.attention.registry import register_mixer
from attnlab.positional.base import PositionalScheme


@register_mixer("mla")
class MLA(Mixer):
    """Multi-head latent attention with a decoupled rotary key.

    Args:
        kv_latent_dim: ``d_c``, width of the cached latent. Default ``4 * head_dim`` (512 for
            DeepSeek-V2's ``d_h = 128``).
        q_latent_dim: ``d_c'``, width of the query bottleneck. Default ``3 * kv_latent_dim``
            (1536 = 3 * 512 in DeepSeek-V2).
        rope_dim: ``d_R``, width of the decoupled rotary key and query. Default
            ``head_dim // 2`` (64 for ``d_h = 128``); must be even.
        absorb: attend in latent space on any call that has a cache, including a multi-token
            prefill chunk (``True``), or rebuild every head's keys and values (``False``); the
            two give the same result.

    Weights, named as in the paper: ``W_DQ``/``W_UQ``/``W_QR`` (query side), ``W_DKV``/
    ``W_UK``/``W_UV`` (latent), ``W_KR`` (shared rotary key) and the output projection ``W_o``.
    """

    accepts = frozenset({"none", "rotary"})
    cache_kind = "kv"

    def __init__(
        self,
        cfg: MixerConfig,
        pos: PositionalScheme,
        layer_idx: int,
        *,
        kv_latent_dim: int | None = None,
        q_latent_dim: int | None = None,
        rope_dim: int | None = None,
        absorb: bool = True,
    ) -> None:
        super().__init__(cfg, pos, layer_idx)
        d_h, H = cfg.head_dim, cfg.n_heads
        self.kv_latent_dim = 4 * d_h if kv_latent_dim is None else kv_latent_dim
        self.q_latent_dim = 3 * self.kv_latent_dim if q_latent_dim is None else q_latent_dim
        self.rope_dim = d_h // 2 if rope_dim is None else rope_dim
        if self.kv_latent_dim < 1 or self.q_latent_dim < 1:
            raise ValueError(
                f"latent widths must be positive, got kv_latent_dim={self.kv_latent_dim} "
                f"and q_latent_dim={self.q_latent_dim}"
            )
        if self.rope_dim < 2 or self.rope_dim % 2 != 0:
            raise ValueError(f"rope_dim must be a positive even number, got {self.rope_dim}")
        self.absorb = absorb

        d_c, d_q, d_r = self.kv_latent_dim, self.q_latent_dim, self.rope_dim
        self.W_DQ = nn.Linear(cfg.d_model, d_q, bias=False)
        self.q_norm = nn.RMSNorm(d_q, eps=1e-6)
        self.W_UQ = nn.Linear(d_q, H * d_h, bias=False)
        self.W_QR = nn.Linear(d_q, H * d_r, bias=False)
        self.W_DKV = nn.Linear(cfg.d_model, d_c, bias=False)
        self.kv_norm = nn.RMSNorm(d_c, eps=1e-6)
        self.W_UK = nn.Linear(d_c, H * d_h, bias=False)
        self.W_UV = nn.Linear(d_c, H * d_h, bias=False)
        self.W_KR = nn.Linear(cfg.d_model, d_r, bias=False)
        self.W_o = nn.Linear(H * d_h, cfg.d_model, bias=False)

    def forward(
        self, x: Tensor, positions: Tensor, cache: Cache | None = None
    ) -> tuple[Tensor, Cache | None]:
        self.aux_loss = None
        B, T, _ = x.shape
        H, d_h, d_r = self.cfg.n_heads, self.cfg.head_dim, self.rope_dim

        # Query side: bottleneck, then a content part and a rotary part per head (Eqs. 12-14).
        c_q = self.q_norm(self.W_DQ(x))
        q_c = self.W_UQ(c_q).view(B, T, H, d_h).transpose(1, 2)
        q_r = self.pos.rotate(self.W_QR(c_q).view(B, T, H, d_r).transpose(1, 2), positions)

        # Key/value side: the latent and the shared rotary key, the only things cached (Eqs. 9, 15).
        c_kv = self.kv_norm(self.W_DKV(x))
        k_r = self.pos.rotate(self.W_KR(x).unsqueeze(1), positions).squeeze(1)

        if cache is None:
            c_all, k_r_all, k_positions = c_kv, k_r, positions
        else:
            assert isinstance(cache, LatentCache), "MLA needs a LatentCache"
            cache.c_kv = c_kv if cache.c_kv is None else torch.cat([cache.c_kv, c_kv], dim=1)
            cache.k_rope = k_r if cache.k_rope is None else torch.cat([cache.k_rope, k_r], dim=1)
            cache.length += T
            c_all, k_r_all = cache.c_kv, cache.k_rope
            k_positions = torch.arange(cache.length, device=x.device)

        mask = build_mask(positions, k_positions)
        scale = (d_h + d_r) ** -0.5  # Eq. 18: the query and key are d_h + d_R wide
        if cache is not None and self.absorb:
            out = self._attend_absorbed(q_c, q_r, c_all, k_r_all, mask, scale)
        else:
            out = self._attend_naive(q_c, q_r, c_all, k_r_all, mask, scale)
        return self.W_o(out.transpose(1, 2).reshape(B, T, -1)), cache

    def _attend_naive(
        self, q_c: Tensor, q_r: Tensor, c: Tensor, k_r: Tensor, mask: Tensor, scale: float
    ) -> Tensor:
        """Rebuild every head's keys and values from the latent (Eqs. 10, 11, 16-18)."""
        B, Tk, _ = c.shape
        H, d_h = self.cfg.n_heads, self.cfg.head_dim
        k_c = self.W_UK(c).view(B, Tk, H, d_h).transpose(1, 2)
        v = self.W_UV(c).view(B, Tk, H, d_h).transpose(1, 2)
        k = torch.cat([k_c, k_r.unsqueeze(1).expand(-1, H, -1, -1)], dim=-1)
        q = torch.cat([q_c, q_r], dim=-1)
        return softmax_attention(q, k, v, mask=mask, scale=scale)

    def _attend_absorbed(
        self, q_c: Tensor, q_r: Tensor, c: Tensor, k_r: Tensor, mask: Tensor, scale: float
    ) -> Tensor:
        """Attend over the latents directly; ``W_UK`` moves into the query, ``W_UV`` after the sum.

        With ``q~_h = W_UK,h^T q_c,h`` the score is ``q~_h . c_j + q_r,h . k_r,j``, and the head
        output is ``W_UV,h (sum_j a_hj c_j)``. Every head reads the same ``c`` and ``k_r``, so
        this is multi-query attention with ``d_c + d_R`` wide keys and ``d_c`` wide values. The
        saving is in the cache: ``softmax_attention`` expands the shared head to ``H`` heads, so
        a fused kernel is what removes that copy.
        """
        H, d_h = self.cfg.n_heads, self.cfg.head_dim
        w_uk = self.W_UK.weight.view(H, d_h, -1)  # [H, d_h, d_c]
        w_uv = self.W_UV.weight.view(H, d_h, -1)
        q_abs = torch.einsum("bhtd,hdc->bhtc", q_c, w_uk)
        q = torch.cat([q_abs, q_r], dim=-1)
        k = torch.cat([c, k_r], dim=-1).unsqueeze(1)  # one shared key head
        latent_out = softmax_attention(q, k, c.unsqueeze(1), mask=mask, scale=scale)
        return torch.einsum("bhtc,hdc->bhtd", latent_out, w_uv)

    def init_cache(self, batch: int, device: torch.device, dtype: torch.dtype) -> LatentCache:
        return LatentCache()

    def cache_bytes(self, context_len: int, dtype: torch.dtype, batch: int = 1) -> int:
        """``(d_c + d_R) * T * B * element size``: the latent plus the shared rotary key."""
        elsize = torch.empty((), dtype=dtype).element_size()
        return (self.kv_latent_dim + self.rope_dim) * context_len * batch * elsize
