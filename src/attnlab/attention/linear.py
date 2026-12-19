"""Linear attention with the elu(x) + 1 feature map ("Transformers are RNNs").

Problem answered. Softmax attention costs ``O(T^2)`` time and a cache that grows with every
token. Replace ``exp(q.k)`` by a product of feature maps ``phi(q).phi(k)`` and matrix
multiplication regroups: ``(phi(Q) phi(K)^T) V = phi(Q) (phi(K)^T V)``. With a causal mask the
sum ``S_t = sum_{j<=t} phi(k_j) v_j^T`` is a running total, so the layer is an RNN whose whole
memory is one ``[d, d]`` matrix (plus a ``[d]`` normaliser), however long the context.

Cost introduced. ``elu(x) + 1`` is only a stand-in for the exponential kernel: attention
weights are blunter than softmax's, so recall of specific earlier tokens is weaker. The state
is finite, so old content is never forgotten but only blurred by new writes (no decay, no
overwrite rule; gated linear attention and the delta rule are the later fixes).

Per head, with ``phi(x) = elu(x) + 1`` (strictly positive)::

    S_t = S_{t-1} + phi(k_t) v_t^T          z_t = z_{t-1} + phi(k_t)
    y_t = phi(q_t)^T S_t / (phi(q_t)^T z_t + 1e-6)

The numerator and denominator come out of one call to the shared kernel: ``v`` gets a column
of ones appended, so the kernel's ``[d_k, d_v + 1]`` state holds ``S`` in its first ``d_v``
columns and ``z`` in the last. The cache stores them apart (``RecurrentState.state`` and
``.norm``) and joins them on read. Full forwards use the chunked kernel, one-token decode the
recurrent one; both compute in float32 (see :mod:`attnlab.attention._recurrent`).

No positional scheme is applied (the model has no position-dependent term in the state), so
only ``"none"`` and the model-level additive schemes are accepted.

Notes: ``knowledge_base/notes/linear-attention.md``. Primary source: Katharopoulos, Vyas,
Pappas and Fleuret, "Transformers are RNNs: Fast Autoregressive Transformers with Linear
Attention", arXiv:2006.16236.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from attnlab.attention._recurrent import gated_linear_chunked, gated_linear_recurrent
from attnlab.attention.base import Mixer, MixerConfig
from attnlab.attention.cache import Cache, RecurrentState
from attnlab.attention.registry import register_mixer
from attnlab.positional.base import PositionalScheme

DENOMINATOR_EPS = 1e-6


@register_mixer("linear")
class LinearAttention(Mixer):
    """Multi-head linear attention (feature map ``elu + 1``), constant-size decode state.

    Args:
        chunk_size: block length of the chunked kernel used when more than one token is
            processed at once.

    ``cfg.n_kv_heads`` is unused: keys and values have one head per query head.
    """

    accepts = frozenset({"none"})
    cache_kind = "state"

    def __init__(
        self,
        cfg: MixerConfig,
        pos: PositionalScheme,
        layer_idx: int,
        *,
        chunk_size: int = 64,
    ) -> None:
        super().__init__(cfg, pos, layer_idx)
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be a positive integer, got {chunk_size}")
        self.chunk_size = chunk_size
        d, h = cfg.head_dim, cfg.n_heads
        self.W_q = nn.Linear(cfg.d_model, h * d, bias=False)
        self.W_k = nn.Linear(cfg.d_model, h * d, bias=False)
        self.W_v = nn.Linear(cfg.d_model, h * d, bias=False)
        self.W_o = nn.Linear(h * d, cfg.d_model, bias=False)

    def _heads(self, t: Tensor) -> Tensor:
        B, T, _ = t.shape
        return t.view(B, T, self.cfg.n_heads, self.cfg.head_dim).transpose(1, 2)

    def forward(
        self, x: Tensor, positions: Tensor, cache: Cache | None = None
    ) -> tuple[Tensor, Cache | None]:
        self.aux_loss = None
        B, T, _ = x.shape
        d = self.cfg.head_dim
        cdt = torch.promote_types(x.dtype, torch.float32)
        q = F.elu(self._heads(self.W_q(x)).to(cdt)) + 1.0
        k = F.elu(self._heads(self.W_k(x)).to(cdt)) + 1.0
        v = self._heads(self.W_v(x)).to(cdt)
        v_aug = torch.cat([v, torch.ones_like(v[..., :1])], dim=-1)  # [B, H, T, d + 1]

        initial = None
        if cache is not None:
            assert isinstance(cache, RecurrentState), "linear attention needs a RecurrentState"
            assert cache.state is not None and cache.norm is not None
            initial = torch.cat([cache.state, cache.norm[..., None]], dim=-1)

        if T == 1:
            out, state = gated_linear_recurrent(q, k, v_aug, None, initial)
        else:
            out, state = gated_linear_chunked(q, k, v_aug, None, initial, self.chunk_size)
        y = out[..., :d] / (out[..., d:] + DENOMINATOR_EPS)

        if cache is not None:
            assert isinstance(cache, RecurrentState)
            cache.state = state[..., :d].contiguous()
            cache.norm = state[..., d].contiguous()
            cache.length += T
        y = y.transpose(1, 2).reshape(B, T, -1).to(x.dtype)
        return self.W_o(y), cache

    def init_cache(self, batch: int, device: torch.device, dtype: torch.dtype) -> RecurrentState:
        """Zero state; always float32 (the recurrent state ignores the model dtype)."""
        h, d = self.cfg.n_heads, self.cfg.head_dim
        return RecurrentState(
            state=torch.zeros(batch, h, d, d, dtype=torch.float32, device=device),
            norm=torch.zeros(batch, h, d, dtype=torch.float32, device=device),
        )

    def cache_bytes(self, context_len: int, dtype: torch.dtype, batch: int = 1) -> int:
        """``4 * B * H * (d * d + d)``: float32 state plus normaliser, independent of length."""
        h, d = self.cfg.n_heads, self.cfg.head_dim
        return 4 * batch * h * (d * d + d)
