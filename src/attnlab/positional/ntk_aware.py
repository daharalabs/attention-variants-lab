"""NTK-aware scaled RoPE: stretch the context by changing the base, not the positions.

The problem it answered: position interpolation squeezes every frequency by the same factor, so
the fast-rotating pairs that separate neighbouring tokens are blurred, and it needs a fine-tune.
The argument from neural-tangent-kernel theory is that a network struggles to learn
high-frequency detail from low-frequency inputs, so linear squeezing is "very sub-optimal". The
fix is a change of base: replace ``b`` by ``b' = b * s ** (d / (d - 2))``. The lowest-frequency
pair then slows down by exactly ``s`` (it matches linear interpolation), while the highest
frequency, ``theta_0 = 1``, does not change at all, and the pairs in between are spread
geometrically. The model needs no fine-tune to benefit, and only the ``inv_freq`` table changes.

The cost it introduced: nothing is interpolated cleanly. Some dimensions are slightly
*extrapolated*, so fine-tuning with it gives worse results than PI, and the real extension does
not match ``s`` (in practice ``s`` has to be set above the target ratio). It also has no principled
choice of base, which YaRN's per-dimension ramp later supplies. Attention compute and the KV
cache are unchanged.

This is a community result, not a paper: the idea is a forum post, and the formal write-up is the
YaRN paper's Appendix A.2 (Eqs. 17-22), which this module follows.

Knowledge-base note: ``knowledge_base/notes/ntk-aware-rope.md``.
Primary sources: bloc97, "NTK-Aware Scaled RoPE allows LLaMA models to have extended (8k+)
context size without any fine-tuning and minimal perplexity degradation", r/LocalLLaMA post
14lz7j5; Peng, Quesnelle, Fan and Shippole, "YaRN: Efficient Context Window Extension of Large
Language Models", arXiv:2309.00071 (Appendix A.2, p. 13).
"""

from __future__ import annotations

import torch
from torch import Tensor

from attnlab.positional._scaled import ScaledRoPE
from attnlab.positional.registry import register_positional


def ntk_base(base: float, scale: float, dim: int) -> float:
    """``b' = b * scale ** (dim / (dim - 2))`` (YaRN Eq. 19); needs ``dim >= 4``."""
    if dim < 4:
        raise ValueError(f"NTK scaling needs a rotary width of at least 4, got {dim}")
    return base * scale ** (dim / (dim - 2))


@register_positional("rope_ntk")
class NTKAware(ScaledRoPE):
    """RoPE whose frequencies come from the enlarged base ``b * scale ** (d / (d - 2))``."""

    name = "rope_ntk"

    def inv_freq(
        self, dim: int, device: torch.device, dtype: torch.dtype = torch.float32
    ) -> Tensor:
        """``b' ** (-arange(0, dim, 2) / dim)`` with ``b'`` from :func:`ntk_base`."""
        exponent = torch.arange(0, dim, 2, device=device, dtype=dtype) / dim
        return ntk_base(self.base, self.scale, dim) ** (-exponent)
