"""Shared constructor of the length-extension schemes (an unregistered ``RoPE`` subclass).

Position interpolation, NTK-aware scaling, dynamic NTK and YaRN all describe the same
situation: a RoPE model trained on ``original_len`` positions that must now read ``scale``
times as many. They differ only in *which* of RoPE's three hooks they change, so they share the
constructor and its validation here and override one hook each.
"""

from __future__ import annotations

from attnlab.positional.rope import RoPE


class ScaledRoPE(RoPE):
    """RoPE that knows its extension factor.

    Args:
        scale: ``s = L' / L``, the factor by which the context grows (at least 1).
        original_len: ``L``, the number of positions the model was trained on.
        base: RoPE base ``b``, as in :class:`~attnlab.positional.rope.RoPE`.
    """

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
    ) -> None:
        if scale < 1.0:
            raise ValueError(f"scale must be at least 1 (it is L' / L), got {scale}")
        if original_len < 1:
            raise ValueError(f"original_len must be positive, got {original_len}")
        super().__init__(
            d_model=d_model,
            n_heads=n_heads,
            head_dim=head_dim,
            max_seq_len=max_seq_len,
            base=base,
        )
        self.scale = scale
        self.original_len = original_len
