"""Sinusoidal absolute positions: a fixed, parameter-free vector added to each embedding.

The problem it answered: self-attention is permutation-invariant, so a model with no
recurrence and no convolution cannot tell "dog bites man" from "man bites dog" unless order is
put into its input. The Transformer adds to every token embedding a vector of sines and
cosines at geometrically spaced frequencies, one sinusoid per pair of dimensions::

    PE[p, 2i]     = sin(p / 10000 ** (2i / d_model))
    PE[p, 2i + 1] = cos(p / 10000 ** (2i / d_model))

Low dimensions oscillate fast and separate neighbours; high dimensions oscillate slowly and
separate distant positions. The paper multiplies the embedding weights by ``sqrt(d_model)``
(Sec. 3.4, ``embedding_scale``); the usual reading is that this keeps the position vector from
swamping the token embeddings.

The cost it introduced: the signal enters once, at the bottom of the stack, so deep layers must
carry it forward. Nothing tells the model what to do at positions it never trained on: the
paper hoped the fixed form would extrapolate to longer sequences but did not test it, and later
work found it does not: Press et al. (arXiv:2108.12409) report that sinusoidal extrapolation
stops working a few dozen tokens past the training length, which motivated relative, rotary and
linear-bias schemes.

Positions inside the table are looked up in the buffer ``pe``; positions past ``max_seq_len``
are computed on the fly from the same formula, so there is no length limit.

Knowledge-base note: ``knowledge_base/notes/sinusoidal-pe.md``.
Primary source: Vaswani et al., "Attention Is All You Need", arXiv:1706.03762.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from attnlab.positional.base import PositionalScheme
from attnlab.positional.registry import register_positional

_BASE = 10000.0


def _sinusoid_table(positions: Tensor, d_model: int) -> Tensor:
    """``[len(positions), d_model]`` float32 rows of the formula, built in float64.

    The angles are computed on the CPU in float64 and rounded to float32 once: a float32 angle
    ``p / 10000 ** (2i / d)`` loses the low-order bits that matter for large ``p``.
    """
    p = positions.to("cpu", torch.float64)[:, None]
    exponent = torch.arange(0, d_model, 2, dtype=torch.float64) / d_model
    angles = p / _BASE**exponent
    table = torch.empty(p.shape[0], d_model, dtype=torch.float64)
    table[:, 0::2] = angles.sin()
    table[:, 1::2] = angles.cos()
    return table.to(torch.float32)


@register_positional("sinusoidal")
class Sinusoidal(PositionalScheme):
    """Fixed sine/cosine position vectors added to the (rescaled) token embeddings."""

    name = "sinusoidal"
    kind = "additive"

    def __init__(self, *, d_model: int, n_heads: int, head_dim: int, max_seq_len: int) -> None:
        if d_model % 2 != 0:
            raise ValueError(f"sinusoidal positions need an even d_model, got {d_model}")
        super().__init__(
            d_model=d_model, n_heads=n_heads, head_dim=head_dim, max_seq_len=max_seq_len
        )
        self.embedding_scale = math.sqrt(d_model)
        # Not persistent: it is a pure function of the dimensions, so checkpoints omit it.
        self.register_buffer(
            "pe", _sinusoid_table(torch.arange(max_seq_len), d_model), persistent=False
        )
        self.pe: Tensor

    def embed(self, positions: Tensor) -> Tensor:
        """Rows ``[T, d_model]`` for ``positions [T]``; any non-negative position works."""
        if positions.numel() > 0 and int(positions.min()) < 0:
            raise ValueError(f"negative position {int(positions.min())} is not defined")
        if positions.numel() == 0 or int(positions.max()) < self.max_seq_len:
            return self.pe[positions]
        return _sinusoid_table(positions, self.d_model).to(self.pe.device)
