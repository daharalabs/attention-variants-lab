"""Save and load training checkpoints.

A checkpoint is one file holding the model weights, the optimiser state, the number of
completed updates and the run config as plain dicts. Only tensors, numbers, strings and
dicts go in, so it loads with ``torch.load(weights_only=True)``: opening someone else's
checkpoint cannot run code.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
from torch import nn

from attnlab.train.config import RunConfig


def save_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    cfg: RunConfig,
) -> None:
    """Write ``model``, ``optimizer``, ``step`` (completed updates) and ``cfg`` to ``path``.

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
    }
    tmp = path.with_name(path.name + ".tmp")
    torch.save(blob, tmp)
    os.replace(tmp, path)


def load_checkpoint(
    path: Path, *, model: nn.Module, optimizer: torch.optim.Optimizer | None = None
) -> tuple[int, dict[str, Any]]:
    """Load weights into ``model`` (and state into ``optimizer`` if given).

    Returns ``(step, config_dict)``: the number of updates the checkpoint had completed and
    the saved run config as a plain dict. Tensors are mapped to the device of the receiving
    parameters. The model must have the same architecture as the saved one
    (``load_state_dict`` is strict).
    """
    blob = torch.load(Path(path), map_location="cpu", weights_only=True)
    model.load_state_dict(blob["model"])
    if optimizer is not None:
        optimizer.load_state_dict(blob["optimizer"])
    return int(blob["step"]), dict(blob["config"])
