#!/usr/bin/env python3
"""Print the KV/state cache bytes of the E3 layer schedules as a Markdown table.

Usage::

    uv run python scripts/schedule_cache_table.py --config configs/base_30m.yaml

Each pattern (``D`` = Gated DeltaNet, ``G`` = grouped-query attention, repeated to fill the
stack) is built as a model with the config's dimensions and ``--n-layers`` layers, and the
cache size comes from ``DecoderLM.cache_bytes``. Three config values are overridden, because
the base config is built for the single-mixer experiments, and the output header lists them:

* ``n_layers`` becomes ``--n-layers`` (default 8): the patterns have 8 symbols and
  ``base_30m.yaml`` has 6 layers.
* ``n_kv_heads`` becomes ``--n-kv-heads`` (default 2) when the config leaves it unset:
  ``gqa`` needs fewer KV heads than query heads.
* ``D`` layers get ``--d-positional`` (default ``nope``, no positional encoding): recurrent
  mixers take no rotary.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from attnlab.models.schedule import schedule_cache_table
from attnlab.train.config import load_config

PATTERNS = ("GGGGGGGG", "DDDDDDDD", "DDDGDDDG", "GGDDDDDD", "DDDDDDGG", "DDDDDDDG", "DGDGDGDG")
CONTEXT_LENS = (1024, 8192, 131072)


def format_table(rows: Sequence[dict[str, Any]]) -> str:
    """Markdown table with one line per row."""
    header = "| pattern | context | total bytes | bytes/token | KV layers | state layers |"
    lines = [header, "|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(
            f"| {r['pattern']} | {r['context_len']:,} | {r['total_bytes']:,} "
            f"| {r['bytes_per_token']:,.1f} | {r['kv_layers']} | {r['state_layers']} |"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Print the KV/state cache bytes of the E3 layer schedules as a Markdown table."
    )
    parser.add_argument("--config", type=Path, required=True, help="a run config (YAML)")
    parser.add_argument("--n-layers", type=int, default=8)
    parser.add_argument("--n-kv-heads", type=int, default=2, help="used if the config sets none")
    parser.add_argument("--d-positional", default="nope", help="positional scheme of D layers")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    args = parser.parse_args(argv)

    model_cfg = load_config(args.config).model
    n_kv_heads = model_cfg.n_kv_heads if model_cfg.n_kv_heads is not None else args.n_kv_heads
    cfg = dataclasses.replace(
        model_cfg,
        n_kv_heads=n_kv_heads,
        pattern_positional={**model_cfg.pattern_positional, "D": args.d_positional},
    )
    dtype = getattr(torch, args.dtype)
    rows = schedule_cache_table(cfg, PATTERNS, CONTEXT_LENS, dtype, n_layers=args.n_layers)
    print(
        f"Cache bytes per schedule: {args.config} dimensions, {args.dtype}, batch 1. "
        f"Overrides: n_layers={args.n_layers} (config has {model_cfg.n_layers}), "
        f"n_kv_heads={n_kv_heads}, D layers use positional {args.d_positional!r}"
        f"{' (no positional encoding)' if args.d_positional == 'nope' else ''}.\n"
    )
    print(format_table(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
