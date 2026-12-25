"""The run-result JSON: what a run wrote, with provenance, and a validator for it.

Every run ends by writing ``<results_dir>/<experiment>/<run>.json`` holding the full config,
the seed, the git commit the code was at, and the metrics. The validator is the schema: it
raises ``ValueError`` naming the first bad field, and the writer refuses to write a result
that fails it, so a results file on disk is always well formed.
"""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from attnlab.train.config import RunConfig

SCHEMA_VERSION = 2

_UNKNOWN_GIT = {"commit": "unknown", "dirty": False}


# Directories whose untracked files change what a run executes. Untracked files elsewhere
# (results, checkpoints, coverage output, scratch notes) do not.
_CODE_DIRS = ("src", "configs", "scripts")

# Top-level directories that only hold what runs write. A changed file there (a tracked result
# table rewritten by a later sweep, say) does not change what a run executes.
_OUTPUT_DIRS = ("results", "logs")


def git_info(repo: Path | None = None) -> dict[str, Any]:
    """``{"commit": <full hash>, "dirty": <bool>}`` for the repository containing ``repo``.

    ``repo`` defaults to the directory this package lives in. Outside a git repository, or
    without git installed, it returns ``{"commit": "unknown", "dirty": False}``. ``dirty``
    is true when a tracked file outside ``results/`` and ``logs/`` differs from the commit, or
    when there is an untracked, non-ignored file under ``src/``, ``configs/`` or ``scripts/``,
    i.e. when the commit does not fully describe the code that ran. Outputs such as earlier
    runs' result files (which experiment branches commit) or checkpoints never count, so run 2
    of a sweep is not marked dirty by run 1.

    Call it once at the start of a run: edits made while the run is going do not describe
    the code it started with.
    """
    cwd = Path(__file__).resolve().parent if repo is None else Path(repo)

    def run(*args: str) -> str:
        done = subprocess.run(
            ["git", *args], cwd=cwd, check=True, capture_output=True, text=True, timeout=30
        )
        return done.stdout.strip()

    try:
        commit = run("rev-parse", "HEAD")
        top = Path(run("rev-parse", "--show-toplevel"))
        outputs = [f":(top,exclude){name}" for name in _OUTPUT_DIRS]
        tracked_changes = run("status", "--porcelain", "--untracked-files=no", "--", ":/", *outputs)
        new_code = run(
            "-C", str(top), "ls-files", "--others", "--exclude-standard", "--", *_CODE_DIRS
        )
    except (OSError, subprocess.SubprocessError):
        return dict(_UNKNOWN_GIT)
    return {"commit": commit, "dirty": bool(tracked_changes or new_code)}


def result_path(cfg: RunConfig) -> Path:
    """Where the run's result JSON lives: ``<results_dir>/<experiment>/<run>.json``."""
    return Path(cfg.results_dir) / cfg.experiment / f"{cfg.run}.json"


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_float(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _is_iso8601(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        datetime.fromisoformat(value)
    except ValueError:
        return False
    return True


def _check(obj: dict[str, Any], key: str, ok: Any, expected: str, where: str = "") -> Any:
    """Return ``obj[key]`` if present and ``ok(value)``; otherwise raise naming ``where+key``."""
    name = where + key
    if key not in obj:
        raise ValueError(f"run result is missing {name!r}")
    if not ok(obj[key]):
        raise ValueError(f"run result field {name!r} must be {expected}, got {obj[key]!r}")
    return obj[key]


def validate_run_result(obj: dict[str, Any]) -> None:
    """Check a run-result dict against the schema; raise ``ValueError`` naming the first bad field.

    Required top level: ``schema_version`` (int), ``experiment``, ``run``, ``git_commit``,
    ``device``, ``torch_version``, ``numpy_version`` (str), ``seed`` (int), ``git_dirty``
    (bool), ``data_meta_sha256`` (str, or ``None`` when the run had no shard data), ``config``
    (dict), ``started_at`` and ``finished_at`` (ISO 8601), ``metrics`` (dict). Required
    metrics: ``final_train_loss``, ``final_train_loss_avg``, ``final_val_loss``,
    ``train_tokens_per_s`` (numbers),
    ``tokens_seen``, ``num_params`` (the total), ``num_embedding_params`` and
    ``num_non_embedding_params`` (ints) and a non-empty ``history`` of
    ``{step, train_loss, train_loss_avg, val_loss | None, lr, train_seconds | None}`` entries
    (``train_loss_avg`` is the mean training loss over the updates since the previous entry;
    ``train_seconds`` is the cumulative training time when the entry was written, ``None`` at
    step 0). ``metrics.device_name`` is the CUDA device's name, or ``None`` off CUDA.
    ``resumes`` is a list of ``{step, checkpoint, git_commit, git_dirty, data_meta_sha256}``
    (int, str, str, bool, str or ``None``): one entry per time the run was restarted from a
    checkpoint, with the code and data of the session that restarted it (the top-level
    ``git_commit``, ``git_dirty`` and ``data_meta_sha256`` describe the last session only);
    ``[]`` for a run that was never interrupted.
    ``softmax_impls`` is a list of str: the sorted distinct ``impl`` of the model's mixers
    (``[]`` when none has one; MLA, NSA and CSA have no switch and always run the reference
    softmax), so a speed comparison can check that its arms used the same softmax.
    Optional: ``metrics.peak_memory_bytes`` (int or ``None``), ``metrics.mqar_accuracy`` (number;
    runs trained on synthetic MQAR only), ``checkpoint`` (str) and ``remote_paths`` (``true``
    when a launcher saved the result of a remote run: the paths in ``config`` and ``checkpoint``
    then name files on that machine, not local ones).
    """
    if not isinstance(obj, dict):
        raise ValueError("run result must be a JSON object")
    _check(obj, "schema_version", _is_int, "an integer")
    for key in ("experiment", "run", "git_commit", "device", "torch_version", "numpy_version"):
        _check(obj, key, lambda v: isinstance(v, str), "a string")
    _check(obj, "data_meta_sha256", lambda v: v is None or isinstance(v, str), "a string or null")
    _check(obj, "seed", _is_int, "an integer")
    _check(obj, "git_dirty", lambda v: isinstance(v, bool), "true or false")
    _check(obj, "config", lambda v: isinstance(v, dict), "an object")
    for key in ("started_at", "finished_at"):
        _check(obj, key, _is_iso8601, "an ISO 8601 timestamp")
    if "checkpoint" in obj:
        _check(obj, "checkpoint", lambda v: isinstance(v, str), "a string")
    if "remote_paths" in obj:
        _check(obj, "remote_paths", lambda v: v is True, "true")
    resumes = _check(obj, "resumes", lambda v: isinstance(v, list), "a list")
    for i, resume in enumerate(resumes):
        if not isinstance(resume, dict):
            raise ValueError(f"run result field 'resumes[{i}]' must be an object")
        _check(resume, "step", _is_int, "an integer", f"resumes[{i}].")
        where = f"resumes[{i}]."
        _check(resume, "checkpoint", lambda v: isinstance(v, str), "a string", where)
        _check(resume, "git_commit", lambda v: isinstance(v, str), "a string", where)
        _check(resume, "git_dirty", lambda v: isinstance(v, bool), "true or false", where)
        _check(
            resume,
            "data_meta_sha256",
            lambda v: v is None or isinstance(v, str),
            "a string or null",
            where,
        )
    metrics = _check(obj, "metrics", lambda v: isinstance(v, dict), "an object")

    for key in (
        "final_train_loss",
        "final_train_loss_avg",
        "final_val_loss",
        "train_tokens_per_s",
    ):
        _check(metrics, key, _is_float, "a number", "metrics.")
    for key in ("tokens_seen", "num_params", "num_embedding_params", "num_non_embedding_params"):
        _check(metrics, key, _is_int, "an integer", "metrics.")
    _check(
        metrics,
        "device_name",
        lambda v: v is None or isinstance(v, str),
        "a string or null",
        "metrics.",
    )
    _check(
        metrics,
        "softmax_impls",
        lambda v: isinstance(v, list) and all(isinstance(i, str) for i in v),
        "a list of strings",
        "metrics.",
    )
    if "peak_memory_bytes" in metrics:
        _check(
            metrics,
            "peak_memory_bytes",
            lambda v: v is None or _is_int(v),
            "an integer or null",
            "metrics.",
        )
    if "mqar_accuracy" in metrics:
        _check(metrics, "mqar_accuracy", _is_float, "a number", "metrics.")
    history = _check(
        metrics,
        "history",
        lambda v: isinstance(v, list) and len(v) > 0,
        "a non-empty list",
        "metrics.",
    )
    for i, entry in enumerate(history):
        where = f"metrics.history[{i}]."
        if not isinstance(entry, dict):
            raise ValueError(f"run result field 'metrics.history[{i}]' must be an object")
        _check(entry, "step", _is_int, "an integer", where)
        _check(entry, "train_loss", _is_float, "a number", where)
        _check(entry, "train_loss_avg", _is_float, "a number", where)
        _check(entry, "val_loss", lambda v: v is None or _is_float(v), "a number or null", where)
        _check(entry, "lr", _is_float, "a number", where)
        _check(
            entry, "train_seconds", lambda v: v is None or _is_float(v), "a number or null", where
        )


def write_run_result(
    cfg: RunConfig,
    metrics: dict[str, Any],
    *,
    started_at: str,
    finished_at: str,
    device: str,
    data_meta_sha256: str | None,
    checkpoint: str | None = None,
    git: dict[str, Any] | None = None,
    resumes: Sequence[dict[str, Any]] = (),
) -> Path:
    """Validate and write ``<results_dir>/<experiment>/<run>.json``; return its path.

    Adds the schema version, seed, git commit and dirty flag, torch and numpy versions, the
    SHA-256 of the dataset's ``meta.json`` (``data_meta_sha256``; ``None`` if the run read no
    shards, as with synthetic MQAR) and the full config to ``metrics`` and the timestamps.
    ``git`` is the :func:`git_info` captured when the run started; it is read now only if
    omitted. Nothing is written if validation fails. ``resumes`` lists the checkpoints the run
    was restarted from, as ``{"step", "checkpoint", "git_commit", "git_dirty",
    "data_meta_sha256"}``, oldest first (empty if it never was).
    """
    obj: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "experiment": cfg.experiment,
        "run": cfg.run,
        "seed": cfg.seed,
        "git_commit": "",
        "git_dirty": False,
        "config": cfg.to_dict(),
        "started_at": started_at,
        "finished_at": finished_at,
        "device": device,
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "data_meta_sha256": data_meta_sha256,
        "resumes": [dict(r) for r in resumes],
        "metrics": metrics,
    }
    git = git_info() if git is None else git
    obj["git_commit"], obj["git_dirty"] = git["commit"], git["dirty"]
    if checkpoint is not None:
        obj["checkpoint"] = checkpoint
    validate_run_result(obj)

    path = result_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path
