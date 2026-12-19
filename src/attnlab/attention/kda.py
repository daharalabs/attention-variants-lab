"""Kimi Delta Attention (KDA): Gated DeltaNet with a forget gate per key channel.

Problem answered. Gated DeltaNet decays a whole head with one scalar, so a single gate must
serve every feature. KDA gives each key channel its own decay (the way GLA does), which lets
the model keep some features for long and drop others, while the delta write stays the
classical one: erase along ``k_t``, then add. Binding both rank-one vectors of the
general diagonal-plus-low-rank form to the same ``k_t`` keeps the chunked algorithm cheap.

Cost introduced. A low-rank decay projection (rank = head dimension) and a low-rank output
gate in place of full ones; a per-head-per-channel decay tensor ``[B, H, T, d_k]`` and a
``[C, C, d_k]`` intermediate in the chunked kernel; and the same fixed-size state, so KDA is
used in a hybrid with a few global-attention layers in the paper.

As :class:`~attnlab.attention.deltanet.DeltaNet` plus (paper layout ``[d_k, d_v]``)::

    log alpha_t = -exp(A_log) * softplus(W_a_up W_a_down x_t + dt_bias)      [d_k] per head
    S_t = (I - beta_t k_t k_t^T) Diag(alpha_t) S_{t-1} + beta_t k_t v_t^T
    y_t = W_o( RMSNorm_head(o_t) * sigmoid(W_g_up W_g_down x_t) )

``A_log`` is one value per head and ``dt_bias`` one per head and key channel, with the same
Mamba2 initialisation as Gated DeltaNet (:func:`attnlab.attention.gated_deltanet.mamba2_decay_init`;
the Kimi Linear paper says its decay function is "similar to those used in GDN and Mamba" and
prints no ranges). The paper found a sigmoid output gate better than swish (its Table 1); the
gate's up and down projections have rank ``head_dim``. ``d_k = d_v = head_dim``.

Notes: ``knowledge_base/notes/kimi-linear.md``. Primary source: Kimi Team, "Kimi Linear: An
Expressive, Efficient Attention Architecture", arXiv:2510.26692.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from attnlab.attention.deltanet import DeltaNet
from attnlab.attention.gated_deltanet import mamba2_decay_init
from attnlab.attention.registry import register_mixer


@register_mixer("kda")
class KimiDeltaAttention(DeltaNet):
    """DeltaNet with a low-rank per-key-channel decay and a low-rank sigmoid output gate.

    ``cfg.n_kv_heads`` is unused, as in :class:`~attnlab.attention.deltanet.DeltaNet`.
    """

    def _build_decay(self) -> None:
        rank = self.cfg.head_dim
        self.W_a_down = nn.Linear(self.cfg.d_model, rank, bias=False)
        self.W_a_up = nn.Linear(rank, self.n_heads * self.d_k, bias=False)
        A_log, dt_bias = mamba2_decay_init(self.n_heads, self.n_heads * self.d_k)
        self.A_log = nn.Parameter(A_log)
        self.dt_bias = nn.Parameter(dt_bias)

    def _build_gate(self) -> None:
        rank = self.cfg.head_dim
        self.W_g_down = nn.Linear(self.cfg.d_model, rank, bias=False)
        self.W_g_up = nn.Linear(rank, self.n_heads * self.d_v, bias=False)

    def log_decay(self, x: Tensor) -> Tensor:
        """``log alpha`` ``[B, H, T, d_k]``: ``-exp(A_log) softplus(W_up W_down x + dt_bias)``."""
        compute = torch.promote_types(x.dtype, torch.float32)
        z = self.W_a_up(self.W_a_down(x)).to(compute) + self.dt_bias.to(compute)
        z = self._heads(z, self.d_k)  # [B, H, T, d_k]
        return -self.A_log.to(compute).exp()[None, :, None, None] * F.softplus(z)

    def output_gate(self, x: Tensor) -> Tensor:
        return torch.sigmoid(self.W_g_up(self.W_g_down(x)))
