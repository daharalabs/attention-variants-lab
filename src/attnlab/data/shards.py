"""Token shards: raw little-endian ``uint16`` files plus a ``meta.json`` sidecar.

A shard has no header: it is exactly ``2 * n_tokens`` bytes, so ``np.memmap`` can open it
without reading it and a reader can check its length against the metadata. The sidecar
records the tokenizer, the vocabulary size, where the text came from (dataset, config and
revision, when known) and, for every shard, its token count and a SHA-256 of its bytes, so a
silently truncated or edited shard is caught by :func:`verify_shards` before an experiment
trains on it.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

META_NAME = "meta.json"
DTYPE_NAME = "uint16"
_FILE_DTYPE = np.dtype("<u2")
_MAX_TOKEN = int(np.iinfo(np.uint16).max)


@dataclass(frozen=True)
class ShardInfo:
    """Token count and SHA-256 (hex) of one shard file."""

    n_tokens: int
    sha256: str


@dataclass(frozen=True)
class ShardMeta:
    """Contents of ``meta.json``; ``shards`` maps file name to :class:`ShardInfo`."""

    tokenizer: str
    vocab_size: int
    dtype: str
    shards: dict[str, ShardInfo]
    source: dict[str, str] | None = None
    """Where the text came from (dataset, config, pinned revision); ``None`` if unrecorded."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_shard(path: Path, tokens: np.ndarray) -> ShardInfo:
    """Write ``tokens`` as little-endian ``uint16`` and return its :class:`ShardInfo`.

    Raises ``ValueError`` (and writes nothing) for an array that is not of an integer dtype
    (floats and booleans are refused, so a stray ``float32`` array cannot be silently
    truncated), for an empty or non-1-D array, or for a value outside ``[0, 65535]``.
    """
    if not np.issubdtype(tokens.dtype, np.integer):
        raise ValueError(f"tokens must have an integer dtype, got {tokens.dtype}")
    if tokens.ndim != 1:
        raise ValueError(f"tokens must be 1-D, got shape {tokens.shape}")
    if tokens.size == 0:
        raise ValueError("refusing to write an empty shard")
    if int(tokens.min()) < 0 or int(tokens.max()) > _MAX_TOKEN:
        raise ValueError(
            f"token values must fit in uint16 (0..{_MAX_TOKEN}), "
            f"got range {int(tokens.min())}..{int(tokens.max())}"
        )
    tokens.astype(_FILE_DTYPE).tofile(path)
    return ShardInfo(n_tokens=int(tokens.size), sha256=_sha256_file(path))


def read_shard(path: Path) -> np.memmap:
    """Open a shard read-only as a memory-mapped ``uint16`` array."""
    return np.memmap(path, dtype=_FILE_DTYPE, mode="r")


def write_meta(directory: Path, meta: ShardMeta) -> None:
    """Write ``meta.json`` (sorted keys, so the file is stable across runs)."""
    text = json.dumps(asdict(meta), indent=2, sort_keys=True)
    (directory / META_NAME).write_text(text + "\n", encoding="utf-8")


def read_meta(directory: Path) -> ShardMeta:
    """Read ``meta.json`` from ``directory``."""
    raw = json.loads((directory / META_NAME).read_text(encoding="utf-8"))
    return ShardMeta(
        tokenizer=raw["tokenizer"],
        vocab_size=raw["vocab_size"],
        dtype=raw["dtype"],
        shards={name: ShardInfo(**info) for name, info in raw["shards"].items()},
        source=raw.get("source"),
    )


def meta_sha256(directory: Path) -> str:
    """SHA-256 (hex) of the bytes of ``directory/meta.json``.

    ``meta.json`` lists the SHA-256 of every shard, so this one hash identifies the whole
    dataset a run trained on; results files record it.
    """
    return hashlib.sha256((directory / META_NAME).read_bytes()).hexdigest()


def check_shard_size(directory: Path, name: str, info: ShardInfo) -> None:
    """Raise ``ValueError`` if ``name`` is missing or its length differs from ``info``."""
    path = directory / name
    if not path.is_file():
        raise ValueError(f"shard {name} listed in {META_NAME} is missing from {directory}")
    n_tokens = path.stat().st_size // _FILE_DTYPE.itemsize
    if path.stat().st_size % _FILE_DTYPE.itemsize or n_tokens != info.n_tokens:
        raise ValueError(
            f"shard {name} holds {path.stat().st_size} bytes, "
            f"but {META_NAME} says {info.n_tokens} tokens"
        )


def verify_shards(directory: Path) -> None:
    """Check every shard in ``meta.json``: present, right length, matching SHA-256.

    Raises ``ValueError`` naming the first shard that fails.
    """
    meta = read_meta(directory)
    if meta.dtype != DTYPE_NAME:
        raise ValueError(f"unsupported shard dtype {meta.dtype!r}, expected {DTYPE_NAME!r}")
    for name, info in meta.shards.items():
        check_shard_size(directory, name, info)
        if _sha256_file(directory / name) != info.sha256:
            raise ValueError(f"shard {name} does not match the sha256 recorded in {META_NAME}")
