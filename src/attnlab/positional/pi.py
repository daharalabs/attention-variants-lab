"""Position interpolation (PI): squeeze the new, longer window into the trained position range.

The problem it answered: a RoPE model run past its trained length meets rotation angles it never
saw, and its perplexity explodes (above 10^3 in the paper). Fine-tuning at the longer length
adapts very slowly. PI observes that RoPE can be evaluated at fractional positions, so instead of
extrapolating it *interpolates*: with trained length ``L`` and new length ``L' = s * L``, position
``m`` is fed to RoPE as ``m / s``. Every angle then lies inside the range seen in training, and a
short fine-tune adapts the model to the finer grid. The frequencies ``theta_i`` are unchanged.

The cost it introduced: it needs that fine-tune, and every frequency is squeezed by the same
factor, including the high-frequency pairs that tell neighbouring tokens apart. After PI,
adjacent tokens differ by ``1 / s`` of a step, which is the weakness NTK-aware scaling and YaRN
address. Attention compute and the KV cache are unchanged.

The scale is applied as ``m / s``. The YaRN paper's main text writes PI as ``s * m``, but its
Appendix A.1 (Eq. 16) and the PI paper's Eq. 4 both give ``m * L / L'``.

Knowledge-base note: ``knowledge_base/notes/position-interpolation.md``.
Primary source: Chen, Wong, Chen and Tian, "Extending Context Window of Large Language Models via
Positional Interpolation", arXiv:2306.15595 (Eq. 4, p. 4; Fig. 1, p. 2).
"""

from __future__ import annotations

import torch
from torch import Tensor

from attnlab.positional._scaled import ScaledRoPE
from attnlab.positional.registry import register_positional


@register_positional("rope_pi")
class PositionInterpolation(ScaledRoPE):
    """RoPE with positions divided by ``scale`` before they become angles."""

    name = "rope_pi"

    def scaled_positions(self, positions: Tensor) -> Tensor:
        """``positions / scale``, divided in float64 (float32 on MPS, which has no float64)."""
        dtype = torch.float32 if positions.device.type == "mps" else torch.float64
        return positions.to(dtype) / self.scale
