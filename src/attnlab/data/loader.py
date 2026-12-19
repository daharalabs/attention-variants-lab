"""Deterministic batches from token shards.

Every training batch is a pure function of ``(seed, step)``: the generator is rebuilt from
those two integers on each call, so batch 700 is the same whether a run started at step 0 or
resumed from a checkpoint at step 700, and two runs that differ only in the attention
mechanism see exactly the same text in exactly the same order. That is what lets the lab
compare mechanisms at equal data.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
import torch
from torch import Tensor

from attnlab.data.shards import check_shard_size, read_meta, read_shard


class BatchSource(Protocol):
    """What the training loop needs from a data source: batches by step, and validation batches.

    :class:`TokenShardLoader` and :class:`~attnlab.data.synthetic.MQARBatches` both satisfy it.
    ``batch(step)`` must be a pure function of the source's seed and ``step`` (so a resumed run
    sees the batch it would have seen); both methods return ``(inputs, targets)`` int64 tensors
    of equal shape, where a target of ``-100`` is not scored.
    """

    def batch(self, step: int) -> tuple[Tensor, Tensor]:
        """Training batch number ``step``."""
        ...

    def val_batches(self, max_batches: int | None) -> Iterator[tuple[Tensor, Tensor]]:
        """Up to ``max_batches`` validation batches, the same on every call."""
        ...


class TokenShardLoader:
    """Random-window training batches and a fixed validation walk over token shards.

    ``split="train"`` uses the shards named ``train_*.bin``; ``split="val"`` uses ``val.bin``
    (any shard whose name starts with the split name). Shards are memory-mapped, not loaded.

    Args:
        data_dir: Directory with the shards and ``meta.json``.
        split: ``"train"`` or ``"val"``.
        batch_size: Rows per batch.
        seq_len: Tokens per row of ``x`` (and of ``y``).
        seed: Seed of the training-batch stream; ``step`` must be non-negative.
    """

    def __init__(
        self,
        data_dir: Path,
        split: Literal["train", "val"],
        batch_size: int,
        seq_len: int,
        seed: int,
    ) -> None:
        if batch_size < 1 or seq_len < 1:
            raise ValueError(
                f"batch_size and seq_len must be positive, got {batch_size} and {seq_len}"
            )
        meta = read_meta(data_dir)
        names = sorted(name for name in meta.shards if name.startswith(split))
        if not names:
            raise ValueError(f"no shards for split {split!r} in {data_dir}")
        if split == "val" and names != ["val.bin"]:
            raise ValueError(f"the val split is the single shard val.bin, found {names}")
        for name in names:
            check_shard_size(data_dir, name, meta.shards[name])
            if meta.shards[name].n_tokens < seq_len + 1:
                raise ValueError(
                    f"shard {name} has {meta.shards[name].n_tokens} tokens, fewer than "
                    f"seq_len + 1 = {seq_len + 1}"
                )
        self.split = split
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.seed = seed
        self._shards = [read_shard(data_dir / name) for name in names]
        sizes = np.array([len(s) for s in self._shards], dtype=np.int64)
        self._sizes = sizes
        self._probs = sizes / sizes.sum()

    def batch(self, step: int) -> tuple[Tensor, Tensor]:
        """Return ``(x, y)``, int64 ``[batch_size, seq_len]``, with ``y`` shifted by one.

        A pure function of ``(seed, step)``. Each row picks a shard with probability
        proportional to its token count, then a start offset uniform over the offsets whose
        window of ``seq_len + 1`` tokens stays inside the shard. Rows may overlap.
        """
        rng = np.random.Generator(np.random.PCG64([self.seed, step]))
        shard_idx = rng.choice(len(self._shards), size=self.batch_size, p=self._probs)
        # integers() has an exclusive upper bound: offsets 0 .. n_tokens - seq_len - 1.
        offsets = rng.integers(0, self._sizes[shard_idx] - self.seq_len)
        windows = np.stack(
            [
                self._shards[s][o : o + self.seq_len + 1].astype(np.int64)
                for s, o in zip(shard_idx.tolist(), offsets.tolist(), strict=True)
            ]
        )
        tensor = torch.from_numpy(windows)
        return tensor[:, :-1].contiguous(), tensor[:, 1:].contiguous()

    def val_batches(self, max_batches: int | None) -> Iterator[tuple[Tensor, Tensor]]:
        """Walk ``val.bin`` in consecutive, non-overlapping windows from offset 0.

        The inputs ``x`` tile the file with no gaps and no overlap, so the walk is the same on
        every call (a fixed validation split). A tail too short to fill a whole batch is
        dropped. Yields at most ``max_batches`` batches (all of them if ``None``).
        """
        if self.split != "val":
            raise ValueError(f"val_batches needs split='val', this loader has {self.split!r}")
        tokens = self._shards[0]  # the val split is exactly one shard (checked in __init__)
        n_windows = (len(tokens) - 1) // self.seq_len
        n_batches = n_windows // self.batch_size
        if max_batches is not None:
            n_batches = min(n_batches, max_batches)
        span = self.batch_size * self.seq_len
        for i in range(n_batches):
            chunk = torch.from_numpy(tokens[i * span : (i + 1) * span + 1].astype(np.int64))
            x = chunk[:-1].reshape(self.batch_size, self.seq_len)
            y = chunk[1:].reshape(self.batch_size, self.seq_len)
            yield x, y
