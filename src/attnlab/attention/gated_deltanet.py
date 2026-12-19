"""Gated DeltaNet: the delta rule plus a data-dependent scalar forget gate per head.

Problem answered. Mamba2 forgets fast (one decay ``alpha_t`` scales the whole state each
step) but cannot overwrite a specific association; DeltaNet overwrites one association
precisely but cannot clear stale memory quickly. Gated DeltaNet applies both: decay the state
by ``alpha_t``, then do the targeted delta write. ``alpha_t -> 0`` wipes the memory,
``alpha_t -> 1`` is the pure delta rule.

Cost introduced. One more projection and two more per-head parameters, a gate that has to be
learned (a bad decay either forgets too fast or never), and the chunked kernel's decay
bookkeeping (cumulative log-decays, a ``C x C`` triangular solve per block). The state is
still a fixed ``d_k x d_v`` matrix per head.

As :class:`~attnlab.attention.deltanet.DeltaNet` plus (Gated DeltaNet eq. 10; paper layout
``[d_v, d_k]``)::

    log alpha_t = -exp(A_log) * softplus(W_a x_t + dt_bias)          one scalar per head
    S_t = S_{t-1} (alpha_t (I - beta_t k_t k_t^T)) + beta_t v_t k_t^T
    y_t = W_o( RMSNorm_head(o_t) * SiLU(W_g x_t) )

The decay uses Mamba2's parameterisation, which the paper adopts ("We use Mamba2's
parameterization for alpha", footnote 4). Initialisation, also Mamba2's: ``A = exp(A_log)``
is drawn from ``U(1, 16)`` and ``dt = softplus(dt_bias)`` log-uniformly from ``[1e-3, 1e-1]``
(``dt_bias`` is the inverse softplus of ``dt``). At the start every head therefore forgets
slowly, with a spread of memory lengths across heads. The paper does not print these ranges;
see :func:`mamba2_decay_init` for where they come from. ``A_log`` and ``dt_bias`` are
one-dimensional, so the optimiser puts them in the no-weight-decay group.

Notes: ``knowledge_base/notes/gated-deltanet.md``. Primary source: Yang, Kautz and
Hatamizadeh, "Gated Delta Networks: Improving Mamba2 with Delta Rule", arXiv:2412.06464.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from attnlab.attention.deltanet import DeltaNet
from attnlab.attention.registry import register_mixer

A_INIT_RANGE = (1.0, 16.0)
DT_INIT_RANGE = (1e-3, 1e-1)


def mamba2_decay_init(n_a: int, n_dt: int) -> tuple[Tensor, Tensor]:
    """``(A_log [n_a], dt_bias [n_dt])`` initialised the way Mamba2 initialises its decay.

    ``A ~ U(1, 16)`` and ``dt ~ logU(1e-3, 1e-1)``; ``A_log = log A`` and ``dt_bias`` is the
    inverse softplus ``dt + log(1 - exp(-dt))``, so ``softplus(dt_bias) = dt`` exactly.
    Mamba2 and flash-linear-attention also clamp ``dt`` at ``dt_init_floor=1e-4``; that is a
    no-op for ``dt >= 1e-3``, so "matches the reference" is exact.

    Provenance: neither the Gated DeltaNet nor the Kimi Linear paper states these ranges (both
    only say they follow Mamba2). They are the ``A_init_range=(1, 16)``, ``dt_min=0.001``,
    ``dt_max=0.1`` defaults of the Mamba2 reference code (state-spaces/mamba,
    ``mamba_ssm/modules/mamba2.py``) and of flash-linear-attention's ``KimiDeltaAttention``
    layer. flash-linear-attention's ``GatedDeltaNet`` layer draws ``A`` from ``U(0, 16)``
    instead; this lab uses one initialisation for both mixers, the Mamba2 one.
    """
    a_low, a_high = A_INIT_RANGE
    A = torch.empty(n_a, dtype=torch.float32).uniform_(a_low, a_high)
    dt_low, dt_high = DT_INIT_RANGE
    dt = torch.exp(torch.rand(n_dt) * (math.log(dt_high) - math.log(dt_low)) + math.log(dt_low))
    dt_bias = dt + torch.log(-torch.expm1(-dt))
    return torch.log(A), dt_bias


@register_mixer("gated_deltanet")
class GatedDeltaNet(DeltaNet):
    """DeltaNet with a per-head scalar decay and a SiLU output gate.

    ``cfg.n_kv_heads`` is unused, as in :class:`~attnlab.attention.deltanet.DeltaNet`.
    """

    def _build_decay(self) -> None:
        self.W_a = nn.Linear(self.cfg.d_model, self.n_heads, bias=False)
        A_log, dt_bias = mamba2_decay_init(self.n_heads, self.n_heads)
        self.A_log = nn.Parameter(A_log)
        self.dt_bias = nn.Parameter(dt_bias)

    def _build_gate(self) -> None:
        self.W_g = nn.Linear(self.cfg.d_model, self.n_heads * self.d_v, bias=False)

    def log_decay(self, x: Tensor) -> Tensor:
        """``log alpha`` ``[B, H, T]``: ``-exp(A_log) softplus(W_a x + dt_bias)``, always <= 0."""
        compute = torch.promote_types(x.dtype, torch.float32)
        z = self.W_a(x).to(compute) + self.dt_bias.to(compute)  # [B, T, H]
        return (-self.A_log.to(compute).exp() * F.softplus(z)).transpose(1, 2)

    def output_gate(self, x: Tensor) -> Tensor:
        return F.silu(self.W_g(x))
