"""Tests for the deterministic token shard loader."""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pytest
import torch

from attnlab.data.loader import TokenShardLoader
from attnlab.data.shards import ShardMeta, write_meta, write_shard
from attnlab.data.tokenizer import VOCAB_SIZE

pytestmark = pytest.mark.unit

FIXTURE_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "tiny_corpus"


def _make_corpus(tmp_path: Path, train_sizes: tuple[int, ...], val_size: int) -> Path:
    """Shards whose token at global position i is a unique, recoverable id."""
    shards = {}
    for i, n in enumerate(train_sizes):
        # Distinct value ranges per shard so a batch row identifies its shard.
        tokens = (np.arange(n) % 1000) + 1000 * (i + 1)
        shards[f"train_{i:03d}.bin"] = write_shard(tmp_path / f"train_{i:03d}.bin", tokens)
    shards["val.bin"] = write_shard(tmp_path / "val.bin", np.arange(val_size) % 60000)
    write_meta(tmp_path, ShardMeta("gpt2", VOCAB_SIZE, "uint16", shards))
    return tmp_path


def test_batch_is_pure_function_of_seed_and_step(tmp_path: Path) -> None:
    d = _make_corpus(tmp_path, (5000, 3000), 500)
    a = TokenShardLoader(d, "train", batch_size=4, seq_len=16, seed=3)
    b = TokenShardLoader(d, "train", batch_size=4, seq_len=16, seed=3)

    x1, y1 = a.batch(7)
    x2, y2 = b.batch(7)
    a.batch(8)  # an intervening call must not matter
    x3, y3 = a.batch(7)
    assert torch.equal(x1, x2) and torch.equal(y1, y2)
    assert torch.equal(x1, x3) and torch.equal(y1, y3)

    assert not torch.equal(a.batch(8)[0], x1)
    other_seed = TokenShardLoader(d, "train", batch_size=4, seq_len=16, seed=4)
    assert not torch.equal(other_seed.batch(7)[0], x1)


def test_batch_shapes_dtypes_and_shift(tmp_path: Path) -> None:
    d = _make_corpus(tmp_path, (5000,), 500)
    loader = TokenShardLoader(d, "train", batch_size=5, seq_len=16, seed=0)
    x, y = loader.batch(0)
    assert x.shape == y.shape == (5, 16)
    assert x.dtype == y.dtype == torch.int64


def test_batch_targets_are_shifted() -> None:
    loader = TokenShardLoader(FIXTURE_DIR, "train", batch_size=8, seq_len=32, seed=1)
    for step in range(5):
        x, y = loader.batch(step)
        assert torch.equal(y[:, :-1], x[:, 1:])


def test_batch_rows_are_contiguous_windows_that_stay_inside_a_shard(tmp_path: Path) -> None:
    # Shard i holds ids 1000*(i+1) + (position % 1000), so a window that ran off its shard
    # would show an id from a different range.
    d = _make_corpus(tmp_path, (1100, 1037), 500)
    loader = TokenShardLoader(d, "train", batch_size=64, seq_len=16, seed=0)
    for step in range(10):
        x, y = loader.batch(step)
        full = torch.cat([x, y[:, -1:]], dim=1)  # [B, seq_len + 1] original windows
        shard_of_row = full[:, 0] // 1000
        assert torch.equal(full // 1000, shard_of_row[:, None].expand_as(full))
        pos = full % 1000
        assert torch.all(pos[:, 1:] == (pos[:, :-1] + 1) % 1000)


def test_shards_are_drawn_in_proportion_to_their_size(tmp_path: Path) -> None:
    d = _make_corpus(tmp_path, (9000, 1000), 500)
    loader = TokenShardLoader(d, "train", batch_size=100, seq_len=8, seed=0)
    first_ids = torch.cat([loader.batch(s)[0][:, 0] for s in range(40)])
    frac_big = float((first_ids // 1000 <= 1).float().mean())  # ids 1000-1999 -> big shard
    assert 0.85 < frac_big < 0.95  # expected 0.9 over 4000 draws


def test_batch_reaches_the_last_token_of_a_shard(tmp_path: Path) -> None:
    n = 40
    d = _make_corpus(tmp_path, (n,), 500)
    loader = TokenShardLoader(d, "train", batch_size=64, seq_len=8, seed=0)
    last = 1000 + n - 1
    seen_first = set()
    seen_last = set()
    for step in range(30):
        x, y = loader.batch(step)
        seen_first.update(x[:, 0].tolist())
        seen_last.update(y[:, -1].tolist())
    assert 1000 in seen_first  # offset 0 is reachable
    assert last in seen_last  # offset n - seq_len - 1 is reachable
    assert max(seen_last) == last  # and nothing past the end


def test_val_batches_are_fixed_and_disjoint() -> None:
    loader = TokenShardLoader(FIXTURE_DIR, "val", batch_size=4, seq_len=32, seed=0)
    first = list(loader.val_batches(None))
    second = list(loader.val_batches(None))
    assert len(first) == len(second) >= 2
    for (xa, ya), (xb, yb) in zip(first, second, strict=True):
        assert torch.equal(xa, xb) and torch.equal(ya, yb)

    flat = torch.cat([x.reshape(-1) for x, _ in first])
    val = np.fromfile(FIXTURE_DIR / "val.bin", dtype="<u2")
    # Inputs tile val.bin from offset 0 with no gap and no overlap.
    assert flat.tolist() == val[: flat.numel()].tolist()
    for x, y in first:
        assert torch.equal(y[:, :-1], x[:, 1:])
    # The last window of a batch continues into the first window of the next.
    for (_, y), (x_next, _) in itertools.pairwise(first):
        assert int(y[-1, -1]) == int(x_next[0, 0])


def test_val_batches_max_batches_and_partial_tail(tmp_path: Path) -> None:
    d = _make_corpus(tmp_path, (500,), 1000)
    loader = TokenShardLoader(d, "val", batch_size=3, seq_len=10, seed=0)
    # (1000 - 1) // 10 = 99 windows -> 33 full batches of 3; the rest is dropped.
    assert len(list(loader.val_batches(None))) == 33
    assert len(list(loader.val_batches(2))) == 2
    assert len(list(loader.val_batches(1000))) == 33


def test_fixture_val_yields_three_smoke_batches() -> None:
    loader = TokenShardLoader(FIXTURE_DIR, "val", batch_size=8, seq_len=64, seed=0)
    assert len(list(loader.val_batches(None))) >= 3


def test_val_batches_requires_the_val_split() -> None:
    loader = TokenShardLoader(FIXTURE_DIR, "train", batch_size=2, seq_len=8, seed=0)
    with pytest.raises(ValueError, match="val"):
        next(iter(loader.val_batches(1)))


def test_rejects_shard_shorter_than_one_window(tmp_path: Path) -> None:
    d = _make_corpus(tmp_path, (16,), 500)
    with pytest.raises(ValueError, match="seq_len"):
        TokenShardLoader(d, "train", batch_size=2, seq_len=16, seed=0)


def test_rejects_length_mismatch_with_meta(tmp_path: Path) -> None:
    d = _make_corpus(tmp_path, (500,), 500)
    path = d / "train_000.bin"
    path.write_bytes(path.read_bytes()[:-2])
    with pytest.raises(ValueError, match="tokens"):
        TokenShardLoader(d, "train", batch_size=2, seq_len=8, seed=0)
