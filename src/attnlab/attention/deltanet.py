"""DeltaNet: linear attention whose write first erases what the state already holds for the key.

Problem answered. Linear attention adds every key-value pair to one matrix state, so a key
that appears twice stores *two* overlapping associations and nothing ever gets overwritten;
the readout blurs. The delta rule (the same rule that trains a linear layer online) fixes
that: before writing ``v_t`` under key ``k_t``, read what the state predicts for ``k_t``,
and move the stored value only a fraction ``beta_t`` of the way to the new one. A repeated
key now *replaces* its old value instead of piling up. DeltaNet (Yang et al.) made this
trainable at scale by chunking the recurrence with a triangular solve per block.

Cost introduced. The state is still a fixed ``d_k x d_v`` matrix, so exact long-range
retrieval stays weaker than softmax attention; the write is a rank-one *erase* followed by a
rank-one add, which needs unit-norm keys to stay stable (hence the L2 normalisation); there
is no forgetting gate, so stale content can only be overwritten key by key (Gated DeltaNet
adds that); and the chunked training form carries a ``C x C`` triangular solve per block.

Per head (``d_k = d_v = head_dim``)::

    q_t, k_t = L2Norm(SiLU(ShortConv(W x_t)))            q is then scaled by d_k ** -0.5 (*)
    v_t      = SiLU(ShortConv(W_v x_t))
    beta_t   = sigmoid(W_beta x_t)                        write strength, one per head
    S_t      = S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T     (paper layout [d_v, d_k])
    o_t      = S_t q_t
    y_t      = W_o( RMSNorm_head(o_t) )

The code stores the state as ``[d_k, d_v]`` (the transpose), which is what the shared kernels
in :mod:`attnlab.attention._recurrent` use. A full forward uses the chunked kernel, one-token
decode the recurrent one; both run in float32 and keep the state in float32. The cache also
holds the last ``conv_size - 1`` inputs of each short convolution.

(*) The ``d_k ** -0.5`` query scale is not in the paper; the flash-linear-attention kernels
default to it. The RMSNorm with learned gain before the output projection is in the paper
(its Fig. 2 and the text of section 3.3); it is applied per head here (the paper does not say
per head, flash-linear-attention does).

The subclasses :class:`~attnlab.attention.gated_deltanet.GatedDeltaNet` and
:class:`~attnlab.attention.kda.KimiDeltaAttention` change only two hooks, :meth:`log_decay`
(none here) and :meth:`output_gate` (none here), plus the parameters they need.

Notes: ``knowledge_base/notes/deltanet.md`` (and ``delta-rule-fwp.md`` for the rule itself).
Primary sources: Yang, Wang, Zhang, Shen and Kim, "Parallelizing Linear Transformers with
the Delta Rule over Sequence Length", arXiv:2406.06484; Schlag, Irie and Schmidhuber,
"Linear Transformers Are Secretly Fast Weight Programmers", arXiv:2102.11174.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from attnlab.attention._recurrent import delta_rule_chunked, delta_rule_recurrent
from attnlab.attention._short_conv import ShortConv
from attnlab.attention.base import Mixer, MixerConfig
from attnlab.attention.cache import Cache, RecurrentState
from attnlab.attention.registry import register_mixer
from attnlab.positional.base import PositionalScheme

L2_EPS = 1e-6
CONV_NAMES = ("q", "k", "v")


def l2_normalize(x: Tensor) -> Tensor:
    """``x / sqrt(sum(x^2) + eps)`` over the last axis, computed in at least float32."""
    cdt = torch.promote_types(x.dtype, torch.float32)
    xc = x.to(cdt)
    return (xc * torch.rsqrt(xc.pow(2).sum(-1, keepdim=True) + L2_EPS)).to(x.dtype)


@register_mixer("deltanet")
class DeltaNet(Mixer):
    """Delta-rule linear attention with a short convolution on q, k, v and no decay.

    Args:
        chunk_size: block length of the chunked kernel used when more than one token is
            processed at once.
        conv_size: kernel size of the causal depthwise convolutions on q, k and v.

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
        conv_size: int = 4,
    ) -> None:
        super().__init__(cfg, pos, layer_idx)
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be a positive integer, got {chunk_size}")
        if conv_size < 1:
            raise ValueError(f"conv_size must be a positive integer, got {conv_size}")
        self.chunk_size = chunk_size
        self.conv_size = conv_size
        self.n_heads = cfg.n_heads
        self.d_k = cfg.head_dim
        self.d_v = cfg.head_dim
        h = self.n_heads
        self.W_q = nn.Linear(cfg.d_model, h * self.d_k, bias=False)
        self.W_k = nn.Linear(cfg.d_model, h * self.d_k, bias=False)
        self.W_v = nn.Linear(cfg.d_model, h * self.d_v, bias=False)
        self.conv_q = ShortConv(h * self.d_k, conv_size)
        self.conv_k = ShortConv(h * self.d_k, conv_size)
        self.conv_v = ShortConv(h * self.d_v, conv_size)
        self.W_beta = nn.Linear(cfg.d_model, h, bias=False)
        self._build_decay()
        self._build_gate()
        self.out_norm = nn.RMSNorm(self.d_v, eps=1e-6)
        self.W_o = nn.Linear(h * self.d_v, cfg.d_model, bias=False)

    # -- hooks the family overrides ---------------------------------------------------------
    def _build_decay(self) -> None:
        """Create the decay parameters (none for DeltaNet)."""

    def _build_gate(self) -> None:
        """Create the output-gate parameters (none for DeltaNet)."""

    def log_decay(self, x: Tensor) -> Tensor | None:
        """``log alpha_t <= 0``: ``None`` (no decay), ``[B, H, T]`` or ``[B, H, T, d_k]``."""
        return None

    def output_gate(self, x: Tensor) -> Tensor | None:
        """Multiplicative gate ``[B, T, H * d_v]`` on the normalised heads, or ``None``."""
        return None

    # -- shared machinery -------------------------------------------------------------------
    def _heads(self, t: Tensor, d: int) -> Tensor:
        B, T, _ = t.shape
        return t.view(B, T, self.n_heads, d).transpose(1, 2)

    def project_qkv(
        self, x: Tensor, conv_state: dict[str, Tensor] | None
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor | None, dict[str, Tensor]]:
        """Everything the recurrence consumes, plus the advanced convolution state.

        Returns ``(q, k, v, beta, log_decay, new_conv_state)``: ``q, k`` ``[B, H, T, d_k]``
        after SiLU and L2 normalisation (unit norm; the ``d_k ** -0.5`` scale is applied by
        :meth:`forward`), ``v`` ``[B, H, T, d_v]``, ``beta`` ``[B, H, T]`` in ``(0, 1)``,
        ``log_decay`` as :meth:`log_decay` defines it, and ``{"q", "k", "v"}`` convolution
        states ``[B, C, conv_size - 1]``. ``conv_state=None`` (or ``{}``) starts from zeros.
        """
        conv_state = conv_state or {}
        new_state: dict[str, Tensor] = {}
        projected = {"q": self.W_q(x), "k": self.W_k(x), "v": self.W_v(x)}
        convs = {"q": self.conv_q, "k": self.conv_k, "v": self.conv_v}
        activated: dict[str, Tensor] = {}
        for name in CONV_NAMES:
            y, new_state[name] = convs[name](projected[name], conv_state.get(name))
            activated[name] = F.silu(y)
        q = l2_normalize(self._heads(activated["q"], self.d_k))  # per head, not across heads
        k = l2_normalize(self._heads(activated["k"], self.d_k))
        v = self._heads(activated["v"], self.d_v)
        beta = torch.sigmoid(self.W_beta(x)).transpose(1, 2)
        return q, k, v, beta, self.log_decay(x), new_state

    def forward(
        self, x: Tensor, positions: Tensor, cache: Cache | None = None
    ) -> tuple[Tensor, Cache | None]:
        self.aux_loss = None
        B, T, _ = x.shape
        conv_state = None
        initial = None
        if cache is not None:
            assert isinstance(cache, RecurrentState), (
                f"{type(self).__name__} needs a RecurrentState"
            )
            conv_state, initial = cache.conv, cache.state

        q, k, v, beta, log_decay, new_conv = self.project_qkv(x, conv_state)
        q = q * self.d_k**-0.5
        if T == 1:
            o, state = delta_rule_recurrent(q, k, v, beta, log_decay, initial)
        else:
            o, state = delta_rule_chunked(q, k, v, beta, log_decay, initial, self.chunk_size)

        if cache is not None:
            assert isinstance(cache, RecurrentState)
            cache.state = state
            cache.conv = new_conv
            cache.length += T
        o = self.out_norm(o).transpose(1, 2).reshape(B, T, -1)
        gate = self.output_gate(x)
        if gate is not None:
            o = gate * o
        return self.W_o(o), cache

    def init_cache(self, batch: int, device: torch.device, dtype: torch.dtype) -> RecurrentState:
        """Zero float32 state and zero convolution histories in ``dtype``."""
        h = self.n_heads
        widths = {"q": h * self.d_k, "k": h * self.d_k, "v": h * self.d_v}
        return RecurrentState(
            state=torch.zeros(batch, h, self.d_k, self.d_v, dtype=torch.float32, device=device),
            conv={
                name: torch.zeros(batch, c, self.conv_size - 1, dtype=dtype, device=device)
                for name, c in widths.items()
            },
        )

    def cache_bytes(self, context_len: int, dtype: torch.dtype, batch: int = 1) -> int:
        """``4 B H d_k d_v + elsize B (K - 1)(C_q + C_k + C_v)``, independent of the length."""
        h = self.n_heads
        conv_channels = 2 * h * self.d_k + h * self.d_v
        state = 4 * batch * h * self.d_k * self.d_v
        return state + dtype.itemsize * batch * (self.conv_size - 1) * conv_channels
