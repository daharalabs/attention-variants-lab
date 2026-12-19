"""ALiBi: attention with linear biases, a fixed distance penalty on every attention score.

The problem it answered: models are trained at one sequence length ``L`` but used at longer
ones. The paper finds that sinusoidal positions cannot extrapolate past a few dozen tokens
beyond ``L``, that learned positions have no way to encode a position past ``L`` at all, and
that rotary positions improve on sinusoidal but still give unsatisfying results. ALiBi removes
position embeddings altogether. After the query-key dot product it subtracts a penalty
proportional to the distance between the query and the key::

    softmax(q_i K^T / sqrt(d) - m_h * [i - j for j <= i])

``m_h`` is a per-head slope fixed before training. Nearby tokens are penalised least, a built-in
recency bias; steep heads look locally and shallow heads see far. The bias is *not* divided by
``sqrt(d)``, and nothing is added to the embeddings, keys or values, so the KV cache is
unchanged and holds no position state.

The slopes for ``n`` heads are, in the paper (p. 5), the geometric sequence that starts at
``2 ** (-8 / n)`` and uses the same number as its ratio; 8 heads give ``1/2, 1/4, ..., 1/256``.
The paper states that rule for any ``n``, but the authors' released ``get_slopes`` builds the
schedule differently when ``n`` is not a power of two: the slopes of the closest power of two
below ``n``, then every second slope of the sequence for twice that many heads, until there are
``n``. This module follows the released code, so for such ``n`` its slopes are not the paper's
formula (``alibi_slopes(12)`` starts with the 8-head slopes, not ``2 ** (-8 i / 12)``).

The cost it introduced: a fixed recency prior (a head cannot be told to prefer a far token),
which one can expect to hurt tasks that need exact retrieval from far back (the paper does not
test this). Extrapolation is also not unbounded: the best results come at around twice the
training length, although the paper reports that ALiBi "maintains strong performance" at
10,000 tokens, and on WikiText-103 perplexity keeps improving until at least about three times
``L``. The ``[H, T, T]`` bias also needs attention-kernel support to stay memory-efficient at
long ``T``; this reference materialises it.

Future keys are masked by the causal mask, not here; their bias is positive and is ignored.

Knowledge-base note: ``knowledge_base/notes/alibi.md``.
Primary source: Press, Smith and Lewis, "Train Short, Test Long: Attention with Linear Biases
Enables Input Length Extrapolation", arXiv:2108.12409; slopes for other head counts from the
authors' code, github.com/ofirpress/attention_with_linear_biases (``get_slopes``).
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from attnlab.positional.base import PositionalScheme
from attnlab.positional.registry import register_positional


def alibi_slopes(n: int) -> list[float]:
    """The ``n`` head slopes; see the module docstring for the non-power-of-two rule."""

    def power_of_two(n: int) -> list[float]:
        start = 2 ** (-(2 ** -(math.log2(n) - 3)))  # = 2^(-8/n), also the common ratio
        return [start * start**i for i in range(n)]

    if math.log2(n).is_integer():
        return power_of_two(n)
    closest = 2 ** math.floor(math.log2(n))
    return power_of_two(closest) + alibi_slopes(2 * closest)[0::2][: n - closest]


@register_positional("alibi")
class ALiBi(PositionalScheme):
    """Adds ``-slope_h * (q_pos - k_pos)`` to head ``h``'s attention logits."""

    name = "alibi"
    kind = "bias"
    slopes: Tensor  # [H] fixed buffer

    def __init__(self, *, d_model: int, n_heads: int, head_dim: int, max_seq_len: int) -> None:
        super().__init__(
            d_model=d_model, n_heads=n_heads, head_dim=head_dim, max_seq_len=max_seq_len
        )
        # Derived from n_heads alone, so it is not stored in checkpoints.
        self.register_buffer(
            "slopes", torch.tensor(alibi_slopes(n_heads), dtype=torch.float32), persistent=False
        )

    def score_bias(self, q: Tensor, q_pos: Tensor, k_pos: Tensor) -> Tensor:
        """``[1, H, Tq, Tk]`` bias, computed in at least float32 (``q`` itself is unused)."""
        compute = torch.promote_types(q.dtype, torch.float32)
        distance = (q_pos[:, None] - k_pos[None, :]).to(compute)  # [Tq, Tk]
        return (-self.slopes.to(compute)[:, None, None] * distance)[None]
