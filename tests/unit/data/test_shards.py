"""Tests for the uint16 shard format, the sidecar metadata and the tokenizer wrapper."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from attnlab.data.shards import (
    ShardInfo,
    ShardMeta,
    meta_sha256,
    read_meta,
    read_shard,
    verify_shards,
    write_meta,
    write_shard,
)
from attnlab.data.tokenizer import EOT_ID, VOCAB_SIZE, encode_documents

pytestmark = pytest.mark.unit

FIXTURE_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "tiny_corpus"


def _make_dir(tmp_path: Path, tokens: np.ndarray) -> Path:
    info = write_shard(tmp_path / "train_000.bin", tokens)
    write_meta(
        tmp_path,
        ShardMeta(
            tokenizer="gpt2",
            vocab_size=VOCAB_SIZE,
            dtype="uint16",
            shards={"train_000.bin": info},
        ),
    )
    return tmp_path


def test_write_read_roundtrip(tmp_path: Path) -> None:
    tokens = np.array([0, 1, 255, 256, 50255, EOT_ID, 65535], dtype=np.int64)
    path = tmp_path / "s.bin"
    info = write_shard(path, tokens)

    back = read_shard(path)
    assert back.dtype == np.dtype("<u2")
    assert back.tolist() == tokens.tolist()
    assert info.n_tokens == len(tokens)
    # No header: exactly two bytes per token, little endian.
    raw = path.read_bytes()
    assert len(raw) == 2 * len(tokens)
    assert raw[:4] == bytes([0, 0, 1, 0])
    assert info.sha256 == hashlib.sha256(raw).hexdigest()


@pytest.mark.parametrize("bad", [65536, -1])
def test_write_rejects_out_of_range(tmp_path: Path, bad: int) -> None:
    with pytest.raises(ValueError, match="uint16"):
        write_shard(tmp_path / "s.bin", np.array([1, bad], dtype=np.int64))
    assert not (tmp_path / "s.bin").exists()


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.bool_])
def test_write_rejects_non_integer_arrays(tmp_path: Path, dtype: type) -> None:
    with pytest.raises(ValueError, match="integer"):
        write_shard(tmp_path / "s.bin", np.array([0, 1, 1, 0], dtype=dtype))
    assert not (tmp_path / "s.bin").exists()


def test_write_rejects_empty_and_non_1d(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="empty"):
        write_shard(tmp_path / "s.bin", np.array([], dtype=np.uint16))
    with pytest.raises(ValueError, match="1-D"):
        write_shard(tmp_path / "s.bin", np.zeros((2, 3), dtype=np.uint16))


def test_meta_roundtrip(tmp_path: Path) -> None:
    meta = ShardMeta(
        tokenizer="gpt2",
        vocab_size=VOCAB_SIZE,
        dtype="uint16",
        shards={"val.bin": ShardInfo(n_tokens=7, sha256="ab" * 32)},
    )
    write_meta(tmp_path, meta)
    assert read_meta(tmp_path) == meta


def test_meta_source_roundtrip(tmp_path: Path) -> None:
    source = {"dataset": "org/data", "config": "sample", "revision": "ab" * 20}
    meta = ShardMeta(
        tokenizer="gpt2",
        vocab_size=VOCAB_SIZE,
        dtype="uint16",
        shards={"val.bin": ShardInfo(n_tokens=7, sha256="ab" * 32)},
        source=source,
    )
    write_meta(tmp_path, meta)
    assert read_meta(tmp_path).source == source


def test_meta_without_source_reads_as_none() -> None:
    assert read_meta(FIXTURE_DIR).source is None


def test_meta_sha256_changes_when_meta_changes(tmp_path: Path) -> None:
    shards = {"val.bin": ShardInfo(n_tokens=7, sha256="ab" * 32)}
    write_meta(tmp_path, ShardMeta("gpt2", VOCAB_SIZE, "uint16", shards))
    first = meta_sha256(tmp_path)
    assert first == hashlib.sha256((tmp_path / "meta.json").read_bytes()).hexdigest()
    assert meta_sha256(tmp_path) == first
    other = {"val.bin": ShardInfo(n_tokens=8, sha256="ab" * 32)}
    write_meta(tmp_path, ShardMeta("gpt2", VOCAB_SIZE, "uint16", other))
    assert meta_sha256(tmp_path) != first


def test_verify_shards_accepts_intact_data(tmp_path: Path) -> None:
    verify_shards(_make_dir(tmp_path, np.arange(100, dtype=np.uint16)))


def test_verify_shards_detects_corruption(tmp_path: Path) -> None:
    data_dir = _make_dir(tmp_path, np.arange(100, dtype=np.uint16))
    path = data_dir / "train_000.bin"
    raw = bytearray(path.read_bytes())
    raw[10] ^= 0xFF  # flip bits, keep the length
    path.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="sha256"):
        verify_shards(data_dir)


def test_verify_shards_detects_truncation_and_missing_files(tmp_path: Path) -> None:
    data_dir = _make_dir(tmp_path, np.arange(100, dtype=np.uint16))
    path = data_dir / "train_000.bin"
    path.write_bytes(path.read_bytes()[:-2])
    with pytest.raises(ValueError, match="tokens"):
        verify_shards(data_dir)
    path.unlink()
    with pytest.raises(ValueError, match="missing"):
        verify_shards(data_dir)


def test_encode_documents_appends_eot() -> None:
    def fake_encode(text: str) -> list[int]:
        return list(text.encode())  # bytes stand in for BPE ids

    docs = list(encode_documents(["ab", "c"], fake_encode))
    assert [d.dtype for d in docs] == [np.dtype("uint16")] * 2
    assert docs[0].tolist() == [97, 98, EOT_ID]
    assert docs[1].tolist() == [99, EOT_ID]


def test_fixture_corpus_meta_matches_files() -> None:
    verify_shards(FIXTURE_DIR)
    meta = read_meta(FIXTURE_DIR)
    assert meta.tokenizer == "gpt2"
    assert meta.vocab_size == VOCAB_SIZE
    assert set(meta.shards) == {"train_000.bin", "val.bin"}
    assert int(read_shard(FIXTURE_DIR / "train_000.bin").max()) <= EOT_ID
