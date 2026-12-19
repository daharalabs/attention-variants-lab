"""YaRN: interpolate each RoPE dimension according to its wavelength, then raise the temperature.

The problem it answered: position interpolation squeezes all dimensions equally and loses the
high-frequency pairs that encode the order of nearby tokens (it stalls near a scale of 8), while
NTK-aware scaling works without fine-tuning but extrapolates some dimensions and has no
principled base. YaRN treats a dimension by how many rotations ``r`` it makes inside the trained
window ``L``: pair ``d`` has wavelength ``lambda_d = 2 pi b ** (2d / D)`` and makes
``r(d) = L / lambda_d`` rotations in it.

* ``r < alpha``: the wavelength is longer than the window, so the pair only carries absolute
  position; interpolate it fully (``theta / s``, exactly like PI, no extrapolation).
* ``r > beta``: many rotations fit in the window, so the pair carries relative order; leave it.
* In between, blend linearly with the ramp ``gamma(r) = (r - alpha) / (beta - alpha)``:
  ``h(theta_d) = (1 - gamma) * theta_d / s + gamma * theta_d`` (the paper's "NTK-by-parts").

Longer context also flattens attention, so both ``q`` and ``k`` are scaled by
``sqrt(1/t) = 0.1 ln(s) + 1``, applied to cos and sin, so the logits grow by its square. The
paper's defaults for the Llama family are ``alpha = 1`` and ``beta = 32``. The temperature acts
through the rotation, so it reaches every logit term only where the whole score goes through
``rotate``; on multi-head latent attention only the decoupled rotary term ``q_r . k_r`` is
rotated, so the temperature there is partial (``q_c . k_c`` is not scaled).

The code writes the ramp as ``theta_d - (1 - gamma) * theta_d * (1 - 1 / s)``, the same number
as the paper's form, because it is exactly ``theta_d`` at ``s = 1`` (the paper's form is off by
a float32 rounding error there, which position multiplies into a visible rotation error).

The cost it introduced: more hyper-parameters (``alpha``, ``beta`` and the temperature fit, which
comes from LLaMA models and is not a law), and it is still tuned by a short fine-tune. Compute and
KV cache equal RoPE's, because the tables are computed once. The scale is fixed, so ``s`` is
``L' / L`` for the whole run; the paper also describes a dynamic variant, which this module does
not implement.

Knowledge-base note: ``knowledge_base/notes/yarn.md``.
Primary source: Peng, Quesnelle, Fan and Shippole, "YaRN: Efficient Context Window Extension of
Large Language Models", arXiv:2309.00071 (ramp Eqs. 10-13, p. 5; temperature Eqs. 14-15, p. 6).
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from attnlab.positional._scaled import ScaledRoPE
from attnlab.positional.registry import register_positional


@register_positional("rope_yarn")
class YaRN(ScaledRoPE):
    """RoPE with the NTK-by-parts frequency ramp and the ``0.1 ln(s) + 1`` temperature."""

    name = "rope_yarn"

    def __init__(
        self,
        *,
        d_model: int,
        n_heads: int,
        head_dim: int,
        max_seq_len: int,
        scale: float,
        original_len: int,
        base: float = 10000.0,
        alpha: float = 1.0,
        beta: float = 32.0,
    ) -> None:
        if beta <= alpha:
            raise ValueError(f"beta must exceed alpha, got alpha={alpha} and beta={beta}")
        super().__init__(
            d_model=d_model,
            n_heads=n_heads,
            head_dim=head_dim,
            max_seq_len=max_seq_len,
            scale=scale,
            original_len=original_len,
            base=base,
        )
        self.alpha = alpha
        self.beta = beta

    def inv_freq(
        self, dim: int, device: torch.device, dtype: torch.dtype = torch.float32
    ) -> Tensor:
        """NTK-by-parts frequencies ``h(theta_d)`` (Eq. 13) for a rotary width of ``dim``."""
        theta = self.base ** (-torch.arange(0, dim, 2, device=device, dtype=dtype) / dim)
        r = (
            self.original_len * theta / (2 * math.pi)
        )  # rotations in the trained window, L / lambda_d
        gamma = ((r - self.alpha) / (self.beta - self.alpha)).clamp(0.0, 1.0)  # ramp gamma(r)
        # h(theta_d), Eqs. 10-13, rearranged so that scale = 1 returns theta bit for bit
        return theta - (1 - gamma) * theta * (1 - 1 / self.scale)

    def mscale(self) -> float:
        """``0.1 ln(s) + 1`` (Eq. 15), applied to cos and sin so logits scale by its square."""
        return 0.1 * math.log(self.scale) + 1.0
