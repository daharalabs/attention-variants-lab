"""The contract every token mixer implements.

A *mixer* is the part of a decoder layer that moves information between positions: softmax
attention, a sliding window, a linear-attention recurrence and so on. The model treats them
all alike through one signature::

    y, cache = mixer(x, positions, cache)

``x`` is ``[B, T, d_model]``; ``positions`` is a 1-D int64 tensor ``[T]`` of absolute
positions shared across the batch. ``cache is None`` means "no caching" (training or a full
forward) and the returned cache is ``None``; otherwise the cache object is updated in place
and returned, which is what makes one-token-at-a-time decoding possible.

Each mixer also reports how many bytes its cache needs for a given context length
(:meth:`Mixer.cache_bytes`, analytical) so that tests can compare it with what was actually
stored (:meth:`attnlab.attention.cache.Cache.nbytes`, measured).

Writing a standalone mixer
--------------------------

A mixer that does not subclass :class:`attnlab.attention.mha.MHA` (MLA, NSA, CSA and the
fixed-state family are standalone) must provide:

* ``W_o``, its output projection, as an ``nn.Linear`` under exactly that name; the model scales
  it at initialisation and refuses to build a mixer without it.
* ``self.aux_loss = None`` at the start of every ``forward``, then a scalar tensor only if the
  mixer has an auxiliary loss this step; a stale loss from an earlier call must never leak.
* ``cache_bytes(context_len, dtype, batch)`` equal to the measured ``nbytes`` of the cache that
  ``init_cache`` returns after that many tokens (the contract suite checks it for every mixer).
* ``init_cache(batch, device, dtype)`` returning an empty cache of the matching kind.
* ``accepts``, the positional kinds it applies itself (a recurrent mixer with no positions takes
  only ``"none"``; one with rotary keys takes ``"none"`` and ``"rotary"``; the MHA family also
  takes ``"bias"``), and ``cache_kind`` (``"kv"``, ``"state"`` or ``"mixed"``).
* ``forward(x, positions, cache)`` returning ``(y, cache)``, with ``cache`` ``None`` in and out
  when no caching was asked for.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Literal

import torch
from torch import Tensor, nn

from attnlab.attention.cache import Cache

if TYPE_CHECKING:
    from attnlab.positional.base import PositionalScheme


@dataclass(frozen=True)
class MixerConfig:
    """Shapes shared by every mixer of a model (per-mechanism options are extra kwargs)."""

    d_model: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    n_layers: int
    max_seq_len: int

    def __post_init__(self) -> None:
        if self.n_heads < 1:
            raise ValueError(f"n_heads must be at least 1, got {self.n_heads}")
        if self.n_kv_heads < 1:
            raise ValueError(f"n_kv_heads must be at least 1, got {self.n_kv_heads}")


class Mixer(nn.Module, ABC):
    """Base class of every token mixer.

    Class attributes:
        accepts: positional-scheme kinds the mixer applies itself. ``"additive"`` is always
            allowed because the model adds it to the embeddings, and ``"none"`` needs nothing.
        cache_kind: what the layer's cache holds (``"kv"``, ``"state"`` or ``"mixed"``); the
            hybrid-schedule table counts layers by it.

    Attributes:
        pos: the positional scheme. Public and rebindable on purpose, so a model transform
            (for example a context-extension method) can swap it after construction.
        W_o: the output projection, an ``nn.Linear``. Every mixer must expose it under this
            name: the model scales it at initialisation by ``1 / sqrt(2 * n_layers)`` and
            refuses to build a mixer without it.
        aux_loss: optional auxiliary training loss; a mixer sets it to ``None`` at the start
            of each forward and to a scalar tensor if it has one.
    """

    accepts: ClassVar[frozenset[str]] = frozenset({"none", "rotary"})
    cache_kind: ClassVar[Literal["kv", "state", "mixed"]] = "kv"

    def __init__(self, cfg: MixerConfig, pos: PositionalScheme, layer_idx: int) -> None:
        super().__init__()
        if pos.kind not in self.accepts | {"none", "additive"}:
            raise ValueError(f"{type(self).__name__} cannot use positional scheme {pos.name!r}")
        self.cfg = cfg
        self.pos = pos
        self.layer_idx = layer_idx
        self.aux_loss: Tensor | None = None

    @abstractmethod
    def forward(
        self, x: Tensor, positions: Tensor, cache: Cache | None = None
    ) -> tuple[Tensor, Cache | None]:
        """Mix ``x [B, T, d_model]``; return ``(y [B, T, d_model], cache)``."""

    @abstractmethod
    def init_cache(self, batch: int, device: torch.device, dtype: torch.dtype) -> Cache:
        """An empty cache for this mixer."""

    @abstractmethod
    def cache_bytes(self, context_len: int, dtype: torch.dtype, batch: int = 1) -> int:
        """Analytical cache size after ``context_len`` tokens (recurrent state in float32)."""
