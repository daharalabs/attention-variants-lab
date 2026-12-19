"""Shaw relative positions: a learned vector per clipped offset, added to keys and values.

The problem it answered: the Transformer injects position once, at the input, with absolute
encodings that tie the representation to a sequence length. Shaw et al. instead treat each pair
of positions ``(i, j)`` as an edge carrying a learned vector that depends only on the clipped
offset ``j - i``, and add it where attention is computed::

    e_ij = q_i . (k_j + a^K_ij) / sqrt(d)        z_i = sum_j alpha_ij (v_j + a^V_ij)
    a_ij = w[clip(j - i, -k, k)]

All offsets beyond ``+-k`` share one vector, so there are only ``2k + 1`` vectors per table, and
the model sees the same relation wherever it sits in the sequence.

This module splits ``e_ij`` the way the paper's efficient form does: the usual ``q . k`` term
comes from the mixer, and ``score_bias`` supplies ``q_i . a^K_ij / sqrt(d)``; ``value_term``
supplies ``sum_j alpha_ij a^V_ij`` from the attention weights. Both are computed by first
projecting onto the ``2k + 1`` table rows and then gathering (or, for the values, scattering the
weights into) the row each offset uses, so the ``[T, T, d]`` edge tensor is never built.

Tables ``w_k, w_v`` have shape ``[H, 2k + 1, d]``: unique per layer (``per_layer = True``) and per
head, the paper's base configuration (``max_relative = 16`` by default). With grouped-query
attention the tables are per *query* head. They start at ``N(0, 0.02)``, the harness-wide init
(the paper does not give one), so unlike the zero-initialised T5 table the layers differ from the
start.

The cost it introduced: the score is no longer a single batched ``q K^T`` matmul, so it is
slower (the paper reports 7% fewer steps per second), it needs the attention weights back for
the value term, and so it does not compose with fused attention kernels.

Knowledge-base note: ``knowledge_base/notes/shaw-relative-pos.md``.
Primary source: Shaw, Uszkoreit and Vaswani, "Self-Attention with Relative Position
Representations", arXiv:1803.02155.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from attnlab.positional.base import PositionalScheme
from attnlab.positional.registry import register_positional

_INIT_STD = 0.02


@register_positional("shaw")
class ShawRelative(PositionalScheme):
    """Per-head key and value tables indexed by the clipped offset ``k_pos - q_pos``."""

    name = "shaw"
    kind = "bias"
    per_layer = True

    def __init__(
        self,
        *,
        d_model: int,
        n_heads: int,
        head_dim: int,
        max_seq_len: int,
        max_relative: int = 16,
    ) -> None:
        super().__init__(
            d_model=d_model, n_heads=n_heads, head_dim=head_dim, max_seq_len=max_seq_len
        )
        self.max_relative = max_relative
        rows = 2 * max_relative + 1
        self.w_k = nn.Parameter(torch.randn(n_heads, rows, head_dim) * _INIT_STD)
        self.w_v = nn.Parameter(torch.randn(n_heads, rows, head_dim) * _INIT_STD)

    def _row_index(self, q_pos: Tensor, k_pos: Tensor) -> Tensor:
        """Table row ``[Tq, Tk]`` for each pair: ``clip(k_pos - q_pos, -k, k) + k``."""
        offset = k_pos[None, :] - q_pos[:, None]
        return offset.clamp(-self.max_relative, self.max_relative) + self.max_relative

    def score_bias(self, q: Tensor, q_pos: Tensor, k_pos: Tensor) -> Tensor:
        """``q_i . a^K_ij / sqrt(d)``, ``[B, H, Tq, Tk]``."""
        row = self._row_index(q_pos, k_pos)  # [Tq, Tk]
        by_row = torch.einsum("bhqd,hrd->bhqr", q, self.w_k.to(q.dtype))  # [B, H, Tq, 2k+1]
        gather = row.expand(*by_row.shape[:2], -1, -1)
        return by_row.gather(-1, gather) / math.sqrt(q.shape[-1])

    def value_term(self, weights: Tensor, q_pos: Tensor, k_pos: Tensor) -> Tensor:
        """``sum_j alpha_ij a^V_ij``, ``[B, H, Tq, d]``."""
        row = self._row_index(q_pos, k_pos)
        # Sum the weights of all keys that share a table row, then mix the rows once.
        by_row = weights.new_zeros(*weights.shape[:-1], 2 * self.max_relative + 1)
        by_row.scatter_add_(-1, row.expand_as(weights), weights)
        return torch.einsum("bhqr,hrd->bhqd", by_row, self.w_v.to(weights.dtype))
