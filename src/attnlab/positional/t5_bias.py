"""T5 relative position bias: a learned scalar per head for each bucket of key-query offset.

The problem it answered: absolute position embeddings fix a maximum length, and Shaw et al.'s
relative embeddings fix that but add a position vector into every key and value, at a cost in
memory and speed. T5 keeps the relative idea and makes it cheap: nothing is added to the
embeddings, keys or values. Instead, each attention logit gets a *scalar* learned bias chosen by
the offset between key and query::

    softmax(q_i K^T / sqrt(d) + b_h[bucket(i - j)])

Offsets are grouped into 32 buckets whose widths grow logarithmically up to an offset of 128;
every larger offset shares the last bucket. Each head has its own bias per bucket, and the
table is **shared by every layer** (``per_layer = False``), so a model holds ``32 * H`` position
parameters in total. The table starts at zero, so a fresh model is position-blind.

The paper describes the buckets only in words; the function here (``t5_bucket``) is the causal
(``bidirectional=False``) case of the released mesh-tensorflow ``_relative_position_bucket``:
offsets 0-15 each get their own bucket, larger offsets share the 16 remaining buckets
log-spaced, and offsets of 128 and beyond (and a few just below) all land in bucket 31. A key
*after* the query has a negative offset; it maps to bucket 0 and is removed by the causal mask.
The paper does not say whether the ``q K^T`` term is scaled by ``1 / sqrt(d)``; this module keeps
the harness's scale and adds the bias unscaled.

The cost it introduced: the ``[H, T, T]`` bias stops plain fused attention kernels from being
used unless they accept a bias, and a layer is "insensitive to relative position beyond 128
tokens", so long-range order is only built indirectly across layers. The paper does not ablate
the design.

Knowledge-base note: ``knowledge_base/notes/t5-relative-bias.md``.
Primary sources: Raffel et al., "Exploring the Limits of Transfer Learning with a Unified
Text-to-Text Transformer", arXiv:1910.10683 (Section 2.1); bucket function from the
mesh-tensorflow library (github.com/tensorflow/mesh), ``_relative_position_bucket`` in
``mesh_tensorflow/transformer/transformer_layers.py``.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from attnlab.positional.base import PositionalScheme
from attnlab.positional.registry import register_positional


def t5_bucket(
    q_pos: Tensor, k_pos: Tensor, num_buckets: int = 32, max_distance: int = 128
) -> Tensor:
    """Bucket index ``[Tq, Tk]`` (int64, in ``[0, num_buckets)``) of each query-key offset.

    The causal bucket function: ``n = q_pos - k_pos`` is the distance into the past (negative,
    future keys, clamp to 0). Below ``num_buckets // 2`` the bucket is ``n`` itself; above it
    the buckets are log-spaced up to ``max_distance`` and capped at ``num_buckets - 1``.
    """
    n = (q_pos[:, None] - k_pos[None, :]).clamp(min=0)  # distance into the past
    max_exact = num_buckets // 2
    # log(0) = -inf is never used: where() below picks n for every n < max_exact.
    large = (
        max_exact
        + (
            torch.log(n.float() / max_exact)
            / math.log(max_distance / max_exact)
            * (num_buckets - max_exact)
        ).long()
    )
    large = large.clamp(max=num_buckets - 1)
    return torch.where(n < max_exact, n, large)


@register_positional("t5")
class T5RelativeBias(PositionalScheme):
    """A ``[num_buckets, n_heads]`` bias table, shared across layers, zero-initialised."""

    name = "t5"
    kind = "bias"
    per_layer = False

    def __init__(
        self,
        *,
        d_model: int,
        n_heads: int,
        head_dim: int,
        max_seq_len: int,
        num_buckets: int = 32,
        max_distance: int = 128,
    ) -> None:
        super().__init__(
            d_model=d_model, n_heads=n_heads, head_dim=head_dim, max_seq_len=max_seq_len
        )
        self.num_buckets = num_buckets
        self.max_distance = max_distance
        self.table = nn.Embedding(num_buckets, n_heads)
        nn.init.zeros_(self.table.weight)

    def score_bias(self, q: Tensor, q_pos: Tensor, k_pos: Tensor) -> Tensor:
        """``[1, H, Tq, Tk]`` bias looked up from the table (``q`` itself is unused)."""
        buckets = t5_bucket(q_pos, k_pos, self.num_buckets, self.max_distance)
        return self.table(buckets).permute(2, 0, 1)[None]
