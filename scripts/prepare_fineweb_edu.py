#!/usr/bin/env python3
"""Stream FineWeb-Edu, tokenise it with GPT-2 and write train/val shards.

Usage (downloads on the order of a few hundred MB of text; needs the ``data`` extra)::

    uv sync --extra data
    uv run python scripts/prepare_fineweb_edu.py --out data/fineweb_edu_100M

The ``sample-10BT`` config of ``HuggingFaceFW/fineweb-edu``, pinned to the dataset commit
``REVISION``, is read in stream order. Whole documents go to ``val.bin`` until it holds at
least ``--val-tokens`` tokens (so the validation split is the same on every run), the rest
fill ``train_XXX.bin`` shards of ``--shard-tokens`` tokens until ``--train-tokens`` is reached
(the last shard is cut to fit exactly). A document can straddle two training shards; the
loader never reads across a shard boundary. ``meta.json`` records the source (dataset, config,
revision), token counts and SHA-256 sums; check them with ``attnlab.data.shards.verify_shards``.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np

from attnlab.data.shards import ShardInfo, ShardMeta, write_meta, write_shard
from attnlab.data.tokenizer import VOCAB_SIZE, encode_documents, gpt2_encoder

DATASET = "HuggingFaceFW/fineweb-edu"
CONFIG = "sample-10BT"
# Commit of the dataset repository on the Hugging Face Hub, read from the Hub API on
# 2026-12-19 (the head of the repository then; its last change was 2025-07-11). Pinning it
# makes "the same data" mean the same bytes: the stream order of a sample config can change
# when the repository does.
REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
DEFAULT_TRAIN_TOKENS = 100_000_000
DEFAULT_VAL_TOKENS = 1_048_576
DEFAULT_SHARD_TOKENS = 25_000_000


def build_shards(
    docs: Iterable[str],
    encode: Callable[[str], list[int]],
    out_dir: Path,
    train_tokens: int,
    val_tokens: int,
    shard_tokens: int,
    source: dict[str, str] | None = None,
) -> ShardMeta:
    """Fill ``val.bin`` and ``train_XXX.bin`` shards from ``docs`` and write ``meta.json``.

    Pure apart from file writes (no network): ``docs`` is any iterable of strings. Raises
    ``ValueError`` if the stream ends before the validation or training target is reached.
    ``source`` (dataset, config and revision) is written into ``meta.json`` unchanged.
    """
    if min(train_tokens, val_tokens, shard_tokens) < 1:
        raise ValueError("train_tokens, val_tokens and shard_tokens must be positive")
    out_dir.mkdir(parents=True, exist_ok=True)
    shards: dict[str, ShardInfo] = {}

    val_parts: list[np.ndarray] = []
    n_val = 0
    pending: list[np.ndarray] = []
    n_pending = 0
    n_train = 0
    n_shards = 0

    for doc in encode_documents(docs, encode):
        if n_val < val_tokens:
            val_parts.append(doc)
            n_val += len(doc)
            if n_val >= val_tokens:
                shards["val.bin"] = write_shard(out_dir / "val.bin", np.concatenate(val_parts))
            continue

        pending.append(doc)
        n_pending += len(doc)
        take = min(shard_tokens, train_tokens - n_train)
        if n_pending < take:
            continue
        buf = np.concatenate(pending)
        while len(buf) >= take and n_train < train_tokens:
            name = f"train_{n_shards:03d}.bin"
            shards[name] = write_shard(out_dir / name, buf[:take])
            print(f"wrote {name}: {take} tokens", file=sys.stderr)
            buf = buf[take:]
            n_train += take
            n_shards += 1
            take = min(shard_tokens, train_tokens - n_train)
        if n_train >= train_tokens:
            break
        pending, n_pending = [buf], len(buf)

    if "val.bin" not in shards:
        raise ValueError(f"the stream ended with only {n_val} validation tokens of {val_tokens}")
    if n_train < train_tokens:
        raise ValueError(f"the stream ended with only {n_train} train tokens of {train_tokens}")
    meta = ShardMeta(
        tokenizer="gpt2", vocab_size=VOCAB_SIZE, dtype="uint16", shards=shards, source=source
    )
    write_meta(out_dir, meta)
    return meta


def _stream_fineweb_edu() -> Iterable[str]:
    try:
        from datasets import load_dataset
    except ImportError:
        sys.exit("The `datasets` package is missing. Install it with: uv sync --extra data")
    dataset = load_dataset(DATASET, CONFIG, split="train", streaming=True, revision=REVISION)
    return (row["text"] for row in dataset)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument("--train-tokens", type=int, default=DEFAULT_TRAIN_TOKENS)
    parser.add_argument("--val-tokens", type=int, default=DEFAULT_VAL_TOKENS)
    parser.add_argument("--shard-tokens", type=int, default=DEFAULT_SHARD_TOKENS)
    args = parser.parse_args(argv)

    if (args.out / "meta.json").exists():
        print(f"{args.out} already holds a dataset; remove it first.", file=sys.stderr)
        return 1
    meta = build_shards(
        _stream_fineweb_edu(),
        gpt2_encoder(),
        args.out,
        args.train_tokens,
        args.val_tokens,
        args.shard_tokens,
        source={"dataset": DATASET, "config": CONFIG, "revision": REVISION},
    )
    total = sum(info.n_tokens for info in meta.shards.values())
    print(f"done: {len(meta.shards)} shards, {total} tokens in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
