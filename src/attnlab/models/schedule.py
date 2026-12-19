"""Layer patterns for hybrid stacks, and the cache bytes each schedule needs.

A *pattern* is a string with one symbol per layer slot, repeated to fill the model. The
course convention (its LightningLM V4 schedule is ``DDDGDDDG``) is ``D`` for a
DeltaNet-family layer and ``G`` for a softmax-attention layer; ``pattern_map`` says which
registered mixer each symbol means (default ``{"D": "gated_deltanet", "G": "gqa"}``). Hybrids
exist for a cache reason: a softmax layer's KV cache grows with the context, a delta-rule
layer's state does not, so the ratio and placement of ``G`` layers set how the cache grows.
:func:`schedule_cache_table` puts a number on that for each schedule.

Problem answered: comparing schedules needs the cache cost next to the quality, per context
length, from one function. Cost introduced: a layer's positional scheme no longer has to be
the model's. The recurrent mixers accept only ``"nope"`` (no positional encoding), so a RoPE
model with ``D`` layers must say so explicitly (``pattern_positional={"D": "nope"}``); there is
no silent fallback.

Notes: ``knowledge_base/notes/lightninglm-v4.md`` (the ``DDDGDDDG`` schedule and the ratio
question the E3 experiment asks).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from attnlab.models.config import ModelConfig

DEFAULT_PATTERN_MAP: dict[str, str] = {"D": "gated_deltanet", "G": "gqa"}


def resolve_pattern_map(pattern_map: dict[str, str]) -> dict[str, str]:
    """``pattern_map``, or the default ``D``/``G`` map when it is empty."""
    return dict(pattern_map) if pattern_map else dict(DEFAULT_PATTERN_MAP)


def parse_pattern(pattern: str, n_layers: int, pattern_map: dict[str, str]) -> list[str]:
    """Mixer names for each of ``n_layers`` layers: ``pattern`` repeated to fill the stack.

    An empty ``pattern_map`` means the default map. Raises ``ValueError`` if the pattern is
    empty, its length does not divide ``n_layers``, or a symbol is missing from the map.
    """
    if not pattern:
        raise ValueError("pattern is empty")
    if n_layers % len(pattern) != 0:
        raise ValueError(
            f"pattern {pattern!r} has {len(pattern)} symbols, which does not divide "
            f"n_layers={n_layers}"
        )
    symbol_map = resolve_pattern_map(pattern_map)
    for symbol in pattern:
        if symbol not in symbol_map:
            raise ValueError(
                f"pattern symbol {symbol!r} is not in the pattern map {sorted(symbol_map)}"
            )
    return [symbol_map[s] for s in pattern] * (n_layers // len(pattern))


def schedule_cache_table(
    cfg: ModelConfig,
    patterns: Sequence[str],
    context_lens: Sequence[int],
    dtype: torch.dtype = torch.bfloat16,
    *,
    n_layers: int = 8,
) -> list[dict[str, Any]]:
    """Cache bytes of each schedule at each context length, one row per pair.

    Rows are ``{pattern, context_len, total_bytes, bytes_per_token, kv_layers,
    state_layers}``. The bytes are those of one sequence's cache in ``dtype`` (batch 1), summed
    over layers. A ``G`` (softmax attention) layer holds its K and V cache in ``dtype``:
    ``2 * H_kv * d * T`` elements for ``T`` tokens, so it grows with the context. A ``D``
    (delta-rule) layer holds its recurrent state in float32 whatever ``dtype`` is, plus the
    short-convolution tails in ``dtype``; that is independent of ``T``. ``total_bytes`` is
    :meth:`DecoderLM.cache_bytes <attnlab.models.decoder.DecoderLM.cache_bytes>` of a model
    built from ``cfg`` with the pattern and ``n_layers`` layers (``dataclasses.replace``: the
    caller's config is not changed, and an explicit ``layers`` list is dropped); ``kv_layers``
    and ``state_layers`` count layers whose mixer class has ``cache_kind`` ``"kv"`` or
    ``"state"``, a ``"mixed"`` layer counting in both. Patterns are 8 symbols long and the 30M
    base model has 6 layers, hence the ``n_layers`` override. ``cfg`` must already be
    buildable for every pattern, in particular ``pattern_positional`` for recurrent layers.
    """
    from attnlab.models.decoder import DecoderLM  # imported late: the decoder imports config

    rows: list[dict[str, Any]] = []
    for pattern in patterns:
        model = DecoderLM(dataclasses.replace(cfg, n_layers=n_layers, layers=None, pattern=pattern))
        kinds = [type(block.mixer).cache_kind for block in model.block_list]
        kv_layers = sum(kind in ("kv", "mixed") for kind in kinds)
        state_layers = sum(kind in ("state", "mixed") for kind in kinds)
        for context_len in context_lens:
            total = model.cache_bytes(context_len, dtype)
            rows.append(
                {
                    "pattern": pattern,
                    "context_len": context_len,
                    "total_bytes": total,
                    "bytes_per_token": total / context_len,
                    "kv_layers": kv_layers,
                    "state_layers": state_layers,
                }
            )
    return rows
