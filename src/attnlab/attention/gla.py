"""Gated linear attention (GLA): linear attention whose forgetting is learned and per channel.

Problem answered. Plain linear attention only ever adds to its state, so old content is
blurred by every later write and nothing can be discarded; RetNet-style fixes forget at one
fixed, data-independent rate. GLA lets the input decide: each step multiplies every *key
channel* of the state by a learned gate ``alpha_t in (0, 1)`` before the new write, and the
paper's chunked training algorithm keeps the matrix multiplications tensor-core friendly.

Cost introduced. The state is still finite and has no overwrite rule (a repeated key adds to
the stored association instead of replacing it; that is what the delta rule adds later), the
gate is a low-rank sigmoid rather than full content-based selection, and the chunked form
needs a ``[C, C, d_k]`` intermediate in log space to stay numerically stable.

Per head (``d_k = head_dim // 2``, ``d_v = head_dim``, as in the paper's configuration, so the
layer has about the parameter count of softmax attention)::

    log alpha_t = logsigmoid(x_t W_a1 W_a2 + b) / tau      rank 16, tau = 16
    S_t = diag(alpha_t) S_{t-1} + k_t v_t^T                q is scaled by d_k ** -0.5 (*)
    o_t = S_t^T q_t
    y_t = W_o( swish(x_t W_r) * RMSNorm_head(o_t) )

(*) Not in the paper; the flash-linear-attention kernels default to it. The output gate omits
the paper's bias ``b_r`` (``r_t = Swish(x_t W_r + b_r)``), as flash-linear-attention does.

Deviation from the paper: the per-head normalisation is ``torch.nn.RMSNorm`` (learned gain,
``eps=1e-6`` hard-coded, not the harness ``RMSNorm``) instead of a LayerNorm;
flash-linear-attention's GLA layer also uses an RMSNorm. Full forwards use the chunked kernel,
one-token decode the recurrent one (:mod:`attnlab.attention._recurrent`, computed in float32,
state kept in float32).

Notes: ``knowledge_base/notes/gla.md``. Primary source: Yang, Wang, Shen, Panda and Kim,
"Gated Linear Attention Transformers with Hardware-Efficient Training", arXiv:2312.06635.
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

GATE_RANK = 16
GATE_TAU = 16.0


@register_mixer("gla")
class GLA(Mixer):
    """Gated linear attention with a per-key-channel, input-dependent decay.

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
        if cfg.head_dim % 2 != 0:
            raise ValueError(
                f"gla needs an even head_dim (d_k = head_dim // 2), got {cfg.head_dim}"
            )
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be a positive integer, got {chunk_size}")
        self.chunk_size = chunk_size
        self.n_heads = cfg.n_heads
        self.d_k = cfg.head_dim // 2
        self.d_v = cfg.head_dim
        self.tau = GATE_TAU
        h = self.n_heads
        self.W_q = nn.Linear(cfg.d_model, h * self.d_k, bias=False)
        self.W_k = nn.Linear(cfg.d_model, h * self.d_k, bias=False)
        self.W_v = nn.Linear(cfg.d_model, h * self.d_v, bias=False)
        self.W_r = nn.Linear(cfg.d_model, h * self.d_v, bias=False)  # output gate
        self.W_alpha1 = nn.Linear(cfg.d_model, GATE_RANK, bias=False)
        self.W_alpha2 = nn.Linear(GATE_RANK, h * self.d_k, bias=True)  # bias is b_alpha
        self.out_norm = nn.RMSNorm(self.d_v, eps=1e-6)
        self.W_o = nn.Linear(h * self.d_v, cfg.d_model, bias=False)

    def _heads(self, t: Tensor, d: int) -> Tensor:
        B, T, _ = t.shape
        return t.view(B, T, self.n_heads, d).transpose(1, 2)

    def log_decay(self, x: Tensor) -> Tensor:
        """``log alpha`` ``[B, H, T, d_k]``: ``logsigmoid(x W_a1 W_a2 + b) / tau``, always < 0."""
        z = self.W_alpha2(self.W_alpha1(x))
        compute = torch.promote_types(z.dtype, torch.float32)
        return self._heads(F.logsigmoid(z.to(compute)) / self.tau, self.d_k)

    def forward(
        self, x: Tensor, positions: Tensor, cache: Cache | None = None
    ) -> tuple[Tensor, Cache | None]:
        self.aux_loss = None
        B, T, _ = x.shape
        q = self._heads(self.W_q(x), self.d_k) * self.d_k**-0.5
        k = self._heads(self.W_k(x), self.d_k)
        v = self._heads(self.W_v(x), self.d_v)
        log_alpha = self.log_decay(x)

        initial = None
        if cache is not None:
            assert isinstance(cache, RecurrentState), "gla needs a RecurrentState"
            initial = cache.state

        if T == 1:
            o, state = gated_linear_recurrent(q, k, v, log_alpha, initial)
        else:
            o, state = gated_linear_chunked(q, k, v, log_alpha, initial, self.chunk_size)

        if cache is not None:
            assert isinstance(cache, RecurrentState)
            cache.state = state
            cache.length += T
        o = self.out_norm(o).transpose(1, 2).reshape(B, T, -1)
        return self.W_o(F.silu(self.W_r(x)) * o), cache

    def init_cache(self, batch: int, device: torch.device, dtype: torch.dtype) -> RecurrentState:
        """Zero state; always float32 (the recurrent state ignores the model dtype)."""
        return RecurrentState(
            state=torch.zeros(
                batch, self.n_heads, self.d_k, self.d_v, dtype=torch.float32, device=device
            )
        )

    def cache_bytes(self, context_len: int, dtype: torch.dtype, batch: int = 1) -> int:
        """``4 * B * H * d_k * d_v``: float32 state, independent of the context length."""
        return 4 * batch * self.n_heads * self.d_k * self.d_v
