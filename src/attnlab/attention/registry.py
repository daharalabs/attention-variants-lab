"""Name -> mixer-class registry, so a config can pick a token mixer by string."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, TypeVar

if TYPE_CHECKING:  # runtime imports would be circular: mixers import this module to register
    from attnlab.attention.base import Mixer, MixerConfig
    from attnlab.positional.base import PositionalScheme

M = TypeVar("M", bound="Mixer")

_MIXERS: dict[str, type[Mixer]] = {}


def register_mixer(name: str) -> Callable[[type[M]], type[M]]:
    """Class decorator that registers a mixer under ``name`` (duplicates raise)."""

    def decorator(cls: type[M]) -> type[M]:
        if name in _MIXERS:
            raise ValueError(f"mixer {name!r} is already registered")
        _MIXERS[name] = cls
        return cls

    return decorator


def mixer_class(name: str) -> type[Mixer]:
    """Look up a registered mixer class; unknown names raise ``KeyError`` listing known ones."""
    try:
        return _MIXERS[name]
    except KeyError:
        raise KeyError(f"unknown mixer {name!r}; known mixers: {mixer_names()}") from None


def build_mixer(
    name: str, cfg: MixerConfig, pos: PositionalScheme, layer_idx: int, **kwargs: Any
) -> Mixer:
    """Instantiate the mixer registered as ``name``; extra kwargs go to its constructor."""
    return mixer_class(name)(cfg, pos, layer_idx, **kwargs)


def mixer_names() -> list[str]:
    """Sorted names of every registered mixer (only modules already imported appear)."""
    return sorted(_MIXERS)
