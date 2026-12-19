"""Tests for the pure part of ``scripts/prepare_fineweb_edu.py`` (no network, no datasets)."""

from __future__ import annotations

import importlib.util
import re
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from attnlab.data.shards import read_meta, read_shard, verify_shards
from attnlab.data.tokenizer import EOT_ID

pytestmark = pytest.mark.unit

_spec = importlib.util.spec_from_file_location(
    "prepare_fineweb_edu",
    Path(__file__).resolve().parents[3] / "scripts" / "prepare_fineweb_edu.py",
)
assert _spec and _spec.loader
prepare = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = prepare
_spec.loader.exec_module(prepare)


def _encode(text: str) -> list[int]:
    return list(text.encode())  # one token per byte


def _docs(n: int) -> list[str]:
    return [chr(ord("a") + i % 26) * (5 + i % 4) for i in range(n)]  # 5..8 bytes + EOT each


def test_build_shards_splits_val_first_then_fills_train_exactly(tmp_path: Path) -> None:
    docs = _docs(200)
    meta = prepare.build_shards(
        docs, _encode, tmp_path, train_tokens=100, val_tokens=30, shard_tokens=40
    )

    verify_shards(tmp_path)
    assert read_meta(tmp_path) == meta
    assert sorted(meta.shards) == ["train_000.bin", "train_001.bin", "train_002.bin", "val.bin"]
    assert [meta.shards[f"train_{i:03d}.bin"].n_tokens for i in range(3)] == [40, 40, 20]
    assert meta.shards["val.bin"].n_tokens >= 30

    # val holds whole documents: it starts at the first document and ends on an EOT.
    val = read_shard(tmp_path / "val.bin")
    assert val[: len(docs[0])].tolist() == list(docs[0].encode())
    assert int(val[-1]) == EOT_ID

    # Train continues the same stream right after val, with no gap and no repeat.
    stream = np.concatenate([np.array([*_encode(d), EOT_ID]) for d in docs])
    train = np.concatenate([read_shard(tmp_path / f"train_{i:03d}.bin") for i in range(3)])
    n_val = len(val)
    assert train.tolist() == stream[n_val : n_val + 100].tolist()


def test_build_shards_raises_when_the_stream_is_too_short(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="train"):
        prepare.build_shards(
            _docs(5), _encode, tmp_path / "a", train_tokens=1000, val_tokens=10, shard_tokens=50
        )
    with pytest.raises(ValueError, match="validation"):
        prepare.build_shards(
            _docs(2), _encode, tmp_path / "b", train_tokens=10, val_tokens=1000, shard_tokens=50
        )
    assert not (tmp_path / "a" / "meta.json").exists()


def test_revision_is_a_full_commit_sha() -> None:
    assert re.fullmatch(r"[0-9a-f]{40}", prepare.REVISION)


def test_build_shards_records_the_source(tmp_path: Path) -> None:
    source = {"dataset": prepare.DATASET, "config": prepare.CONFIG, "revision": prepare.REVISION}
    prepare.build_shards(
        _docs(200),
        _encode,
        tmp_path,
        train_tokens=100,
        val_tokens=30,
        shard_tokens=40,
        source=source,
    )
    assert read_meta(tmp_path).source == source


def test_stream_passes_the_pinned_revision(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def load_dataset(*args: object, **kwargs: object) -> list[dict[str, str]]:
        calls.append((args, kwargs))
        return [{"text": "hello"}]

    fake = types.ModuleType("datasets")
    fake.load_dataset = load_dataset  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", fake)

    assert list(prepare._stream_fineweb_edu()) == ["hello"]
    args, kwargs = calls[0]
    assert args == (prepare.DATASET, prepare.CONFIG)
    assert kwargs["revision"] == prepare.REVISION
    assert kwargs["streaming"] is True
