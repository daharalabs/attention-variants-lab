"""Per-layer inference caches, one container per way a mixer can remember the past.

A decoder that generates one token at a time must not recompute the whole prefix, so each
mixer keeps something between calls. What it keeps decides the memory cost per token, which
is the quantity this lab compares across mechanisms:

* :class:`KVCache`        keys and values, growing with the context (standard attention).
* :class:`RingKVCache`    only the last ``window`` keys and values (sliding-window attention).
* :class:`LatentCache`    a compressed latent plus a small rotary key (multi-head latent attention).
* :class:`RecurrentState` a fixed-size state matrix, independent of context (linear attention).
* :class:`CompositeCache` several of the above in one layer (hybrid or multi-branch mixers).

Every cache is a mutable dataclass: a mixer updates it in place and returns the same object.
:meth:`Cache.nbytes` is the *measured* size (sum of ``numel * element_size`` over every tensor
field), which tests compare against each mixer's analytical ``cache_bytes``.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import torch
from torch import Tensor


def _nbytes(obj: object) -> int:
    """Bytes held by a tensor, a cache, or a dict of either; ``None`` counts zero."""
    if isinstance(obj, Tensor):
        return obj.numel() * obj.element_size()
    if isinstance(obj, Cache):
        return obj.nbytes()
    if isinstance(obj, dict):
        return sum(_nbytes(v) for v in obj.values())
    return 0


class Cache:
    """Base class of every cache. Subclasses are dataclasses with a ``length`` field.

    ``length`` is the number of tokens the layer has seen so far (absolute position of the
    next token), not the number of stored entries, which a bounded cache keeps smaller.
    """

    length: int

    def nbytes(self) -> int:
        """Measured size in bytes: every tensor field counts ``numel * element_size``."""
        assert dataclasses.is_dataclass(self), "Cache subclasses must be dataclasses"
        return sum(_nbytes(getattr(self, f.name)) for f in dataclasses.fields(self))


@dataclass
class KVCache(Cache):
    """Growing key/value cache. ``k``, ``v``: ``[B, H_kv, T, d]``."""

    k: Tensor | None = None
    v: Tensor | None = None
    length: int = 0

    def append(self, k: Tensor, v: Tensor | None) -> tuple[Tensor, Tensor | None]:
        """Concatenate new entries on dim -2 and return the full ``(K, V)``.

        ``v`` may be ``None`` for key-only caches (for example indexer keys); then no
        values are stored and the returned ``V`` is ``None``.
        """
        self.k = k if self.k is None else torch.cat([self.k, k], dim=-2)
        if v is not None:
            self.v = v if self.v is None else torch.cat([self.v, v], dim=-2)
        self.length += k.shape[-2]
        return self.k, self.v


@dataclass
class RingKVCache(Cache):
    """Sliding-window key/value cache: stores only the last ``window`` entries.

    Storage follows the Mistral layout: it grows by concatenation until it holds ``window``
    entries, then token ``pos`` lives in slot ``pos % window`` (old entries are overwritten,
    memory stops growing). :meth:`append` always hands back keys in position order, so
    callers never see the rotation.
    """

    window: int
    k: Tensor | None = None
    v: Tensor | None = None
    length: int = 0

    def _in_position_order(self, t: Tensor | None) -> Tensor | None:
        """Undo the slot rotation of a stored tensor (oldest first)."""
        if t is None:
            return None
        start = max(0, self.length - self.window)  # position of the oldest stored entry
        return torch.roll(t, shifts=-(start % self.window), dims=-2)

    def append(self, k: Tensor, v: Tensor | None = None) -> tuple[Tensor, Tensor | None, Tensor]:
        """Add a chunk and return ``(K, V, positions)`` in position order, oldest first.

        The returned set is the last ``min(length, window - 1)`` previously held entries
        followed by the whole new chunk, so a prefill chunk longer than the window still sees
        every key its queries can attend to (at most ``window + T_new - 1`` entries). With a
        single new token that is exactly the last ``window`` entries. Only the last ``window``
        entries of ``held + chunk`` are stored afterwards.
        """
        n_new = k.shape[-2]
        held_k = self._in_position_order(self.k)
        held_v = self._in_position_order(self.v)
        n_held = 0 if held_k is None else held_k.shape[-2]
        take = min(n_held, self.window - 1)

        def join(held: Tensor | None, new: Tensor) -> Tensor:
            return new if held is None else torch.cat([held, new], dim=-2)

        all_k = join(held_k, k)
        all_v = None if v is None else join(held_v, v)
        first = n_held - take  # index into all_* of the first returned entry
        ret_k = all_k[..., first:, :]
        ret_v = None if all_v is None else all_v[..., first:, :]
        base = self.length - n_held  # absolute position of all_*[0]
        positions = torch.arange(base + first, self.length + n_new, device=k.device)

        # Store the last `window` entries, rotated so that position p sits in slot p % window.
        self.length += n_new
        keep = all_k.shape[-2] - self.window
        oldest = max(0, self.length - self.window)

        def store(t: Tensor) -> Tensor:
            t = t[..., max(0, keep) :, :]
            if t.shape[-2] == self.window:
                t = torch.roll(t, shifts=oldest % self.window, dims=-2)
            return t

        self.k = store(all_k)
        self.v = None if all_v is None else store(all_v)
        return ret_k, ret_v, positions


@dataclass
class LatentCache(Cache):
    """Multi-head latent attention cache: ``c_kv [B, T, d_c]`` and ``k_rope [B, T, d_R]``."""

    c_kv: Tensor | None = None
    k_rope: Tensor | None = None
    length: int = 0


@dataclass
class RecurrentState(Cache):
    """Fixed-size state of a recurrent / linear-attention mixer (never grows with context).

    ``state [B, H, d_k, d_v]`` and ``norm [B, H, d_k]`` (linear attention only) are float32;
    ``conv[name] [B, C, K-1]`` holds the last inputs of each short causal convolution.
    """

    state: Tensor | None = None
    norm: Tensor | None = None
    conv: dict[str, Tensor] = field(default_factory=dict)
    length: int = 0


@dataclass
class CompositeCache(Cache):
    """Named sub-caches of one layer (a mixer that keeps several kinds of memory)."""

    parts: dict[str, Cache] = field(default_factory=dict)
    length: int = 0
