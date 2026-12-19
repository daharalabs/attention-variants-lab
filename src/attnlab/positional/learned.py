"""Learned absolute positions: one trainable vector per position, added to each embedding.

The problem it answered: a fully convolutional sequence model has no recurrent state, so it
does not know where in the sequence it is. Convolutional Seq2Seq gives each position its own
row in a second embedding table, looked up and added to the word embedding. Unlike the
sinusoidal formula, nothing is fixed: the model learns whatever positional features it needs.
GPT-1 and BERT kept the design.

The cost it introduced: a hard length limit. The table has ``max_seq_len`` rows, so a longer
sequence has no vector at all, and rows near the limit that training rarely reached are poorly
trained. There is nothing relative about it and no extrapolation. This module raises a
``ValueError`` for any position past the table instead of silently clamping or wrapping.

The table is initialised ``N(0, 0.02)``, the harness-wide embedding init (the original paper
used a standard deviation of 0.1). The scheme owns this init: ``DecoderLM`` leaves it alone
instead of re-drawing it at ``cfg.init_std``.

Knowledge-base note: ``knowledge_base/notes/learned-abs-pos.md``.
Primary source: Gehring et al., "Convolutional Sequence to Sequence Learning",
arXiv:1705.03122.
"""

from __future__ import annotations

from torch import Tensor, nn

from attnlab.positional.base import PositionalScheme
from attnlab.positional.registry import register_positional

_INIT_STD = 0.02


@register_positional("learned")
class LearnedAbsolute(PositionalScheme):
    """A trainable ``[max_seq_len, d_model]`` table indexed by absolute position."""

    name = "learned"
    kind = "additive"

    def __init__(self, *, d_model: int, n_heads: int, head_dim: int, max_seq_len: int) -> None:
        super().__init__(
            d_model=d_model, n_heads=n_heads, head_dim=head_dim, max_seq_len=max_seq_len
        )
        self.table = nn.Embedding(max_seq_len, d_model)
        nn.init.normal_(self.table.weight, mean=0.0, std=_INIT_STD)

    def embed(self, positions: Tensor) -> Tensor:
        """Rows ``[T, d_model]`` for ``positions [T]``; raises past the end of the table."""
        if positions.numel() > 0:
            highest = int(positions.max())
            if highest >= self.max_seq_len:
                raise ValueError(
                    f"position {highest} exceeds learned table length {self.max_seq_len}"
                )
            if int(positions.min()) < 0:
                raise ValueError(f"negative position {int(positions.min())} has no learned row")
        return self.table(positions)
