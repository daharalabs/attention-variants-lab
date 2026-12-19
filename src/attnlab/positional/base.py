"""The interface every positional scheme implements, plus the no-position baseline.

A positional scheme tells attention where tokens are. Schemes differ in *where* they act, so
the base class offers four optional hooks and a mixer calls whichever its scheme uses:

* ``embed``       add a vector to the token embeddings (sinusoidal, learned);
* ``rotate``      rotate queries and keys (RoPE and its length-extension variants);
* ``score_bias``  add a term to the attention logits (ALiBi, T5 bias, Shaw);
* ``value_term``  add a term computed from the attention weights to the output (Shaw).

``kind`` says which hook a scheme uses. Every hook defaults to a no-op, so a scheme overrides
only what it needs. Tensor conventions: ``x [B, H, T, d]``, ``positions [T]`` (int64,
absolute).
"""

from __future__ import annotations

from typing import ClassVar, Literal

from torch import Tensor, nn

from attnlab.positional.registry import register_positional


class PositionalScheme(nn.Module):
    """Base class: stores the model dimensions and provides no-op hooks.

    Class attributes:
        name: registry name.
        kind: ``"none"``, ``"additive"`` (model adds ``embed`` to embeddings), ``"rotary"`` or
            ``"bias"``.
        per_layer: True if the scheme keeps separate parameters per layer.
        exact_cached_decode: False only for a scheme whose cached decode differs from the full
            forward by design (dynamic NTK recomputes its frequencies from the current length).
    """

    name: ClassVar[str]
    kind: ClassVar[Literal["none", "additive", "rotary", "bias"]]
    per_layer: ClassVar[bool] = False
    exact_cached_decode: ClassVar[bool] = True

    embedding_scale: float = 1.0  # multiplier the model applies to token embeddings

    def __init__(self, *, d_model: int, n_heads: int, head_dim: int, max_seq_len: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len

    def embed(self, positions: Tensor) -> Tensor | None:
        """Vector added to the embeddings, ``[T, d_model]``, or ``None``."""
        return None

    def rotate(self, x: Tensor, positions: Tensor, *, inverse: bool = False) -> Tensor:
        """Rotate ``x [B, H, T, d]`` (any even ``d``) by its positions; ``inverse`` undoes it."""
        return x

    def score_bias(self, q: Tensor, q_pos: Tensor, k_pos: Tensor) -> Tensor | None:
        """Logit bias broadcastable to ``[B, H, Tq, Tk]``, already in logit units, or ``None``."""
        return None

    def value_term(self, weights: Tensor, q_pos: Tensor, k_pos: Tensor) -> Tensor | None:
        """Extra output term ``[B, H, Tq, d]`` computed from the attention weights, or ``None``."""
        return None


@register_positional("nope")
class NoPE(PositionalScheme):
    """No positional encoding: attention sees only content (causal masking still leaks order).

    The baseline every other scheme is measured against. The problem it answers: does a decoder
    need explicit positions at all? Under a causal mask each token can count how many tokens it
    attends to, so order information is available without any positional signal, and a model with
    none has nothing tied to a training length. Kazemnejad et al. found that such a model
    generalised to longer inputs better than every explicit scheme they compared (T5 bias, ALiBi,
    RoPE, absolute embeddings) on their synthetic reasoning tasks.

    The cost it introduces: no compute or cache (it adds nothing), but the evidence is from a
    ~107M-parameter model trained from scratch on synthetic tasks, not natural language at scale,
    and removing the rotation from an existing RoPE checkpoint needs recalibration (see DroPE in
    :mod:`attnlab.positional.drope`).

    Knowledge-base note: ``knowledge_base/notes/nope-length-generalization.md``. Primary source:
    Kazemnejad et al., "The Impact of Positional Encoding on Length Generalization in
    Transformers", arXiv:2305.19466.
    """

    name = "nope"
    kind = "none"
