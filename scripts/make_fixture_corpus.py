#!/usr/bin/env python3
"""Tokenise the tiny fixture corpus used by the smoke config and the data tests.

Usage::

    uv run python scripts/make_fixture_corpus.py

Reads ``tests/fixtures/tiny_corpus/tiny_corpus.txt`` (original text written for this
repository, one paragraph per document), encodes it with the GPT-2 tokenizer and writes
``train_000.bin`` (the first 75% of the documents), ``val.bin`` (the last 25%) and
``meta.json`` next to it. Needs the GPT-2 BPE files (tiktoken downloads them on first use).
The outputs are committed, so this only needs re-running if the text changes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from attnlab.data.shards import ShardMeta, write_meta, write_shard
from attnlab.data.tokenizer import VOCAB_SIZE, encode_documents, gpt2_encoder

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "tiny_corpus"
TRAIN_FRACTION = 0.75


def split_documents(text: str) -> list[str]:
    """Paragraphs (separated by blank lines) are the documents."""
    return [para.strip() for para in text.split("\n\n") if para.strip()]


def main() -> None:
    docs = split_documents((FIXTURE_DIR / "tiny_corpus.txt").read_text(encoding="utf-8"))
    n_train_docs = int(len(docs) * TRAIN_FRACTION)
    encode = gpt2_encoder()
    arrays = list(encode_documents(docs, encode))
    train = np.concatenate(arrays[:n_train_docs])
    val = np.concatenate(arrays[n_train_docs:])
    meta = ShardMeta(
        tokenizer="gpt2",
        vocab_size=VOCAB_SIZE,
        dtype="uint16",
        shards={
            "train_000.bin": write_shard(FIXTURE_DIR / "train_000.bin", train),
            "val.bin": write_shard(FIXTURE_DIR / "val.bin", val),
        },
    )
    write_meta(FIXTURE_DIR, meta)
    print(f"{len(docs)} documents: train {train.size} tokens, val {val.size} tokens")


if __name__ == "__main__":
    main()
