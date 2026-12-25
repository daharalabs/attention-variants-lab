"""Save and load training checkpoints.

A checkpoint is one file holding the model weights, the optimiser state, the number of
completed updates, the run config and the training loop's own bookkeeping (``loop_state``:
the results history, the partly filled loss window, the time spent) as plain dicts. Only
tensors, numbers, strings, lists and dicts go in, so it loads with
``torch.load(weights_only=True)``: opening someone else's checkpoint cannot run code.

A run's checkpoints live in one directory, ``step_<n>.pt`` every so often and ``final.pt`` at
the end. :func:`latest_checkpoint` finds the one to resume from and :func:`prune_checkpoints`
keeps the directory from filling the disk. :func:`slim_checkpoint` cuts the checkpoint of a
finished run down to what evaluation reads.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch import nn

from attnlab.train.config import RunConfig

_STEP_FILE = re.compile(r"step_(\d+)\.pt")
# What a slimmed checkpoint keeps: what `load_checkpoint` without an optimiser, `init_from` and
# evaluation read. The optimiser state and the loop state are only needed to resume training.
_EVAL_KEYS = ("model", "step", "config")


def save_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    cfg: RunConfig,
    loop_state: dict[str, Any] | None = None,
) -> None:
    """Write ``model``, ``optimizer``, ``step`` (completed updates) and ``cfg`` to ``path``.

    ``loop_state`` is whatever the training loop needs to continue exactly where it stopped
    (see :func:`attnlab.train.loop.train`); it is stored under ``"loop_state"`` and must hold
    only lists, dicts, numbers, strings and ``None`` so the file still loads with
    ``weights_only=True``. Without it the checkpoint restores weights and optimiser only.

    Parent directories are created. The file is written next to its final name and renamed
    into place, so a run killed mid-save leaves the previous checkpoint intact.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    blob: dict[str, Any] = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "config": cfg.to_dict(),
        "loop_state": {} if loop_state is None else loop_state,
    }
    tmp = path.with_name(path.name + ".tmp")
    torch.save(blob, tmp)
    os.replace(tmp, path)


def _load_blob(
    path: Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    check_config: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    blob: dict[str, Any] = torch.load(Path(path), map_location="cpu", weights_only=True)
    if optimizer is not None and "optimizer" not in blob:
        raise ValueError(
            f"{path} holds no optimiser state (slimmed after its run finished), so training "
            "cannot resume from it; its weights still load. Delete it to train the run again"
        )
    if check_config is not None:
        check_config(dict(blob["config"]))  # may raise: nothing has been loaded yet
    model.load_state_dict(blob["model"])
    if optimizer is not None:
        optimizer.load_state_dict(blob["optimizer"])
    return blob


def load_checkpoint(
    path: Path, *, model: nn.Module, optimizer: torch.optim.Optimizer | None = None
) -> tuple[int, dict[str, Any]]:
    """Load weights into ``model`` (and state into ``optimizer`` if given).

    Returns ``(step, config_dict)``: the number of updates the checkpoint had completed and
    the saved run config as a plain dict. Tensors are mapped to the device of the receiving
    parameters. The model must have the same architecture as the saved one
    (``load_state_dict`` is strict).
    """
    blob = _load_blob(path, model=model, optimizer=optimizer)
    return int(blob["step"]), dict(blob["config"])


def restore_training(
    path: Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    check_config: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[int, dict[str, Any], dict[str, Any]]:
    """Load weights and optimiser state, and return ``(step, saved_config, loop_state)``.

    Everything comes from one read of the file. ``loop_state`` is what
    :func:`save_checkpoint` was given, or ``{}`` for a checkpoint saved without any (an
    older file, or one written for evaluation). ``check_config``, if given, is called with
    the saved config *before* anything is loaded into ``model`` or ``optimizer``, so a
    caller can refuse a checkpoint from a different configuration with its own clear error
    instead of a shape mismatch from ``load_state_dict``.
    """
    blob = _load_blob(path, model=model, optimizer=optimizer, check_config=check_config)
    return int(blob["step"]), dict(blob["config"]), dict(blob.get("loop_state", {}))


def slim_checkpoint(path: Path) -> bool:
    """Rewrite the checkpoint at ``path`` without its optimiser and loop state.

    The model weights, the run config and the step count stay, so :func:`load_checkpoint`
    (without an optimiser), ``init_from`` and evaluation still read the file; training can no
    longer resume from it. Returns ``False``, leaving the file untouched, if it is already
    slim. The new file is written next to the old one and renamed over it, so an interrupted
    rewrite leaves the full checkpoint in place.
    """
    path = Path(path)
    blob = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if set(blob) <= set(_EVAL_KEYS):
        return False
    tmp = path.with_name(path.name + ".tmp")
    try:
        torch.save({key: blob[key] for key in _EVAL_KEYS}, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)  # nothing to remove after a successful rename
    return True


def _step_checkpoints(run_dir: Path) -> list[tuple[int, Path]]:
    """The ``step_<n>.pt`` files of ``run_dir`` as ``(n, path)``, oldest first."""
    if not run_dir.is_dir():
        return []
    found = []
    for path in run_dir.iterdir():
        match = _STEP_FILE.fullmatch(path.name)  # skips step_<n>.pt.tmp and other files
        if match and path.is_file():
            found.append((int(match.group(1)), path))
    return sorted(found)


def latest_checkpoint(run_dir: Path) -> Path | None:
    """The checkpoint a run should resume from: ``final.pt`` if present, else the highest step.

    Returns ``None`` when ``run_dir`` does not exist or holds no checkpoint. A half-written
    ``*.tmp`` file is never returned (the writer renames it into place only when complete).
    """
    run_dir = Path(run_dir)
    final = run_dir / "final.pt"
    if final.is_file():
        return final
    steps = _step_checkpoints(run_dir)
    return steps[-1][1] if steps else None


def prune_checkpoints(run_dir: Path, keep: int, *, protect: Path | None = None) -> list[Path]:
    """Delete all but the ``keep`` newest ``step_<n>.pt`` files of ``run_dir``.

    ``final.pt`` is never deleted. ``keep == 0`` means "keep everything" and deletes nothing.
    "Newest" means the highest step number, which is not always the file written last (a run
    resumed from an older checkpoint may find later, stale files); pass the file just written as
    ``protect`` and it is never deleted, whatever its number. Returns the paths deleted, oldest
    first.
    """
    if keep <= 0:
        return []
    doomed = [
        path
        for _, path in _step_checkpoints(Path(run_dir))[:-keep]
        if protect is None or path != Path(protect)
    ]
    for path in doomed:
        path.unlink()
    return doomed
