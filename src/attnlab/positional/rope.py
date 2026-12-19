"""Rotary position embedding (RoPE): position as a rotation of queries and keys.

The problem it answered: added position vectors (learned or sinusoidal) put absolute position
into the input and give attention no clean notion of *distance*, while relative-bias schemes
change the logits instead of the vectors and sit awkwardly with linear attention. RoPE cuts the
head dimension into ``d / 2`` two-dimensional pairs and rotates pair ``i`` at position ``m`` by
the angle ``m * theta_i`` with ``theta_i = base ** (-2i / d)``. A rotation is orthogonal, so
the dot product of a query at ``m`` and a key at ``n`` depends only on ``m - n``, and vector
norms never change.

The cost it introduced: nothing is learned, so nothing tells the model what to do at positions
it never saw. The low-frequency pairs barely turn inside the training window and are far
outside their range beyond it, which is what the length-extension methods (position
interpolation, NTK-aware scaling, YaRN) later patch. Rotating also touches every q and k
element at every layer, a small elementwise cost on top of attention.

This module rotates *consecutive* pairs ``(2i, 2i + 1)``, the layout of the paper's Eq. 34;
many libraries pair the first half with the second half instead ("rotate-half"). Both are
valid, but weights are not interchangeable between them.

Knowledge-base note: ``knowledge_base/notes/rope.md``.
Primary source: Su et al., "RoFormer: Enhanced Transformer with Rotary Position Embedding",
arXiv:2104.09864.
"""

from __future__ import annotations

import torch
from torch import Tensor

from attnlab.positional.base import PositionalScheme
from attnlab.positional.registry import register_positional


@register_positional("rope")
class RoPE(PositionalScheme):
    """Rotary embedding with ``theta_i = base ** (-2i / d)``.

    Length-extension subclasses change the schedule through three hooks: :meth:`inv_freq`
    (the frequencies), :meth:`scaled_positions` (the positions fed to the angles) and
    :meth:`mscale` (a factor on cos and sin).
    """

    name = "rope"
    kind = "rotary"

    def __init__(
        self,
        *,
        d_model: int,
        n_heads: int,
        head_dim: int,
        max_seq_len: int,
        base: float = 10000.0,
    ) -> None:
        super().__init__(
            d_model=d_model, n_heads=n_heads, head_dim=head_dim, max_seq_len=max_seq_len
        )
        self.base = base

    def inv_freq(
        self, dim: int, device: torch.device, dtype: torch.dtype = torch.float32
    ) -> Tensor:
        """``base ** (-arange(0, dim, 2) / dim)``, one frequency per pair, in ``dtype``."""
        exponent = torch.arange(0, dim, 2, device=device, dtype=dtype) / dim
        return self.base ** (-exponent)

    def scaled_positions(self, positions: Tensor) -> Tensor:
        """Positions that enter the angles (identity here; interpolation methods rescale)."""
        return positions

    def mscale(self) -> float:
        """Factor applied to cos and sin (1.0 here; YaRN raises attention temperature)."""
        return 1.0

    def rotate(self, x: Tensor, positions: Tensor, *, inverse: bool = False) -> Tensor:
        """Rotate pair ``(2i, 2i + 1)`` of ``x [B, H, T, d]`` by ``position * theta_i``.

        Angles, cos and sin are computed in float32 (float64 inputs stay float64), whatever the
        activation dtype: bf16 tables would lose the low-order bits of large angles. The result
        is cast back to ``x.dtype``. ``inverse=True`` negates the angles.
        """
        d = x.shape[-1]
        if d % 2 != 0:
            raise ValueError(f"RoPE needs an even head dimension, got {d}")
        compute = torch.promote_types(x.dtype, torch.float32)
        angles = self.scaled_positions(positions).to(compute)[:, None] * self.inv_freq(
            d, x.device, compute
        )
        scale = self.mscale()
        cos, sin = angles.cos() * scale, angles.sin() * scale
        if inverse:
            sin = -sin
        pairs = x.to(compute).unflatten(-1, (d // 2, 2))
        even, odd = pairs[..., 0], pairs[..., 1]
        rotated = torch.stack([even * cos - odd * sin, even * sin + odd * cos], dim=-1)
        return rotated.flatten(-2).to(x.dtype)
