"""Model configuration: shapes, and which mixer and positional scheme each layer uses.

:class:`ModelConfig` is a plain dataclass so a YAML file can fill it and a checkpoint can
store it (:meth:`ModelConfig.to_dict` / :meth:`ModelConfig.from_dict`). Optional sizes are
``None`` until resolved: ``n_kv_heads`` falls back to ``n_heads``, ``head_dim`` to
``d_model // n_heads`` and ``ffn_hidden`` to the LLaMA convention (``8/3 * d_model`` rounded
up to a multiple of 64).

A layer's choices are one :class:`LayerSpec`; :meth:`ModelConfig.layer_specs` expands the
config into one spec per layer, which is what lets a hybrid model mix mixers. Three ways to
say which mixer each layer uses, in priority order: an explicit ``layers`` list, a repeating
``pattern`` string such as ``"DDDGDDDG"`` (see :mod:`attnlab.models.schedule`), or the single
``mixer`` for every layer.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any

from attnlab.models.schedule import parse_pattern, resolve_pattern_map


@dataclass(frozen=True)
class LayerSpec:
    """What one decoder layer is built from."""

    mixer: str
    mixer_kwargs: dict[str, Any]
    positional: str


@dataclass
class ModelConfig:
    """Shapes and per-layer choices of a :class:`attnlab.models.decoder.DecoderLM`.

    Which mixer a layer uses is resolved as ``layers`` (explicit names, one per layer), else
    ``pattern`` (symbols repeated to fill ``n_layers``, each symbol looked up in
    ``pattern_map``; an empty map means ``{"D": "gated_deltanet", "G": "gqa"}``), else
    ``mixer``. With ``layers`` or ``mixer`` every layer receives ``mixer_kwargs`` and
    ``positional``. With ``pattern`` the kwargs and the positional scheme are per symbol:
    ``pattern_kwargs[symbol]`` (``mixer_kwargs`` is not used) and ``pattern_positional[symbol]``
    (falling back to ``positional``). Recurrent mixers accept only ``"nope"``, so a model with
    ``positional="rope"`` and ``D`` layers needs ``pattern_positional={"D": "nope"}``; the
    fallback is never silent, the layer raises ``ValueError`` without it. Defaults describe
    the 30M-parameter base model.
    """

    vocab_size: int = 50257
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 6
    n_kv_heads: int | None = None
    head_dim: int | None = None
    ffn_hidden: int | None = None
    max_seq_len: int = 1024
    mixer: str = "mha"
    mixer_kwargs: dict[str, Any] = field(default_factory=dict)
    layers: list[str] | None = None
    pattern: str | None = None
    pattern_map: dict[str, str] = field(default_factory=dict)
    pattern_kwargs: dict[str, dict[str, Any]] = field(default_factory=dict)
    pattern_positional: dict[str, str] = field(default_factory=dict)
    positional: str = "rope"
    positional_kwargs: dict[str, Any] = field(default_factory=dict)
    norm_eps: float = 1e-6
    init_std: float = 0.02

    def __post_init__(self) -> None:
        if self.n_heads < 1:
            raise ValueError(f"n_heads must be at least 1, got {self.n_heads}")
        if self.n_kv_heads is not None and self.n_kv_heads < 1:
            raise ValueError(f"n_kv_heads must be at least 1 when set, got {self.n_kv_heads}")

    def resolved_n_kv_heads(self) -> int:
        """``n_kv_heads``, or ``n_heads`` when unset."""
        return self.n_heads if self.n_kv_heads is None else self.n_kv_heads

    def resolved_head_dim(self) -> int:
        """``head_dim``, or ``d_model // n_heads`` when unset (which must divide evenly)."""
        if self.head_dim is not None:
            return self.head_dim
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model={self.d_model} is not divisible by n_heads={self.n_heads}; "
                "set head_dim explicitly"
            )
        return self.d_model // self.n_heads

    def resolved_ffn_hidden(self) -> int:
        """``ffn_hidden``, or ``8/3 * d_model`` rounded up to a multiple of 64 when unset."""
        if self.ffn_hidden is not None:
            return self.ffn_hidden
        raw = -(-8 * self.d_model // 3)  # ceil(8 d_model / 3) in integers
        return -(-raw // 64) * 64

    def layer_specs(self) -> list[LayerSpec]:
        """One :class:`LayerSpec` per layer.

        ``layers`` (which must have ``n_layers`` entries) beats ``pattern``, which beats
        ``mixer``. A pattern's per-symbol overrides must name symbols of its map.
        """
        if self.layers is None and self.pattern is not None:
            return self._pattern_specs(self.pattern)
        names = [self.mixer] * self.n_layers if self.layers is None else list(self.layers)
        if len(names) != self.n_layers:
            raise ValueError(f"layers has {len(names)} entries but n_layers={self.n_layers}")
        return [LayerSpec(name, dict(self.mixer_kwargs), self.positional) for name in names]

    def _pattern_specs(self, pattern: str) -> list[LayerSpec]:
        symbol_map = resolve_pattern_map(self.pattern_map)
        for field_name, overrides in (
            ("pattern_kwargs", self.pattern_kwargs),
            ("pattern_positional", self.pattern_positional),
        ):
            for symbol in overrides:
                if symbol not in symbol_map:
                    raise ValueError(
                        f"{field_name} names symbol {symbol!r}, which is not in the pattern "
                        f"map {sorted(symbol_map)}"
                    )
        names = parse_pattern(pattern, self.n_layers, self.pattern_map)
        symbols = list(pattern) * (self.n_layers // len(pattern))
        return [
            LayerSpec(
                name,
                dict(self.pattern_kwargs.get(symbol, {})),
                self.pattern_positional.get(symbol, self.positional),
            )
            for symbol, name in zip(symbols, names, strict=True)
        ]

    def to_dict(self) -> dict[str, Any]:
        """Plain-dict form (deep-copied) that :meth:`from_dict` turns back into an equal config."""
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelConfig:
        """Build a config from :meth:`to_dict` output; unknown keys raise ``TypeError``."""
        return cls(**data)
