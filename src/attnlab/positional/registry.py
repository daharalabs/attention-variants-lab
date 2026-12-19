"""Name -> positional-scheme registry, so a config can pick a scheme by string."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, TypeVar

if TYPE_CHECKING:  # runtime import would be circular: base registers NoPE through this module
    from attnlab.positional.base import PositionalScheme

P = TypeVar("P", bound="PositionalScheme")

_POSITIONALS: dict[str, type[PositionalScheme]] = {}


def register_positional(name: str) -> Callable[[type[P]], type[P]]:
    """Class decorator that registers a scheme under ``name`` (duplicates raise)."""

    def decorator(cls: type[P]) -> type[P]:
        if name in _POSITIONALS:
            raise ValueError(f"positional scheme {name!r} is already registered")
        _POSITIONALS[name] = cls
        return cls

    return decorator


def build_positional(
    name: str, *, d_model: int, n_heads: int, head_dim: int, max_seq_len: int, **kwargs: Any
) -> PositionalScheme:
    """Instantiate the scheme registered as ``name``; extra kwargs go to its constructor."""
    try:
        cls = _POSITIONALS[name]
    except KeyError:
        raise KeyError(
            f"unknown positional scheme {name!r}; known schemes: {positional_names()}"
        ) from None
    return cls(
        d_model=d_model, n_heads=n_heads, head_dim=head_dim, max_seq_len=max_seq_len, **kwargs
    )


def positional_names() -> list[str]:
    """Sorted names of every registered scheme (only modules already imported appear)."""
    return sorted(_POSITIONALS)
