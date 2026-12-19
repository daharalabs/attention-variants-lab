"""Run ``attnlab.train`` on one cloud GPU with Modal; ``--calibrate`` measures its speed first.

One Modal Volume, ``attnlab``, is mounted at ``/vol``; the data, the results and the checkpoints
all live on it::

    /vol/data/<dataset>/       token shards (uploaded once, by hand)
    /vol/results/<experiment>/<run>.json
    /vol/checkpoints/<experiment>/<run>/step_<n>.pt, final.pt

The launcher (``main``, which runs on your machine) refuses a bad launch before anything is
billed: a working tree with uncommitted changes, a config key that does not exist, an
``init_from`` path that is not on the volume, a local result file that already exists. Then
the training function (``train_remote``) runs on one H100. Its result JSON comes back and is
written to the local ``results/`` tree, where an experiment branch can commit it.

Preemption and retries. The function is retried twice (``modal.Retries``) and every remote run
sets ``resume_from=latest``, so a retry continues from the last checkpoint the volume holds.
For that to work, every retry must receive the very same arguments: the launcher builds the
config text, the override list and the git commit *once*, and Modal re-sends them unchanged.
The paths and ``train.keep_last_checkpoints`` are inside them, which matters because a resumed
run refuses a config that differs from its checkpoint's; the commit is passed in because the
container has no ``.git``. The volume is committed after every checkpoint and at the end, so
what a retry finds is what the last attempt saved.

Worst-case cost. A function bills until its attempt ends, and a timed-out attempt is retried
(assuming Modal retries a timeout, as it does any failure), so one launch costs at most
``(1 + retries) x timeout x $/s`` at 0.001192 USD per second:

* training (``train_remote``): 3 x 90 min = 4.5 h, about 19.3 USD;
* calibration (``calibrate_remote``): 1 x 30 min = 0.5 h, about 2.1 USD (no retries).

These are ceilings for a hung or crashed run, not estimates; a healthy E1 run is far below
them. Calibrate each mixer family separately (the figure is for one mixer's kernels), and
remember the projection leaves out start-up, evaluation, checkpointing, retries and Modal's CPU
and memory charges. A launch is refused before any GPU starts, but ``modal run`` itself builds
the (CPU) image and creates the volume before ``main`` runs.

Failures. A retry only helps when the failure came from the machine (a preemption, an
out-of-memory kill, a network error): those propagate out of ``train_remote`` and Modal retries
them. Failures a retry cannot fix are caught in ``train_remote`` and returned as data instead,
so Modal does not retry and bill them again: a diverged run (non-finite loss or gradient), a run
name already on the volume, a config or data error (``ValueError``, ``FileExistsError``,
``FileNotFoundError``). The launcher prints the reason and exits with status 1; the result is
``{"status": "failed", "reason": ..., "step": ...}`` (``step`` is ``None`` when no update ran).

Where results go. A normal run is saved as ``results/<experiment>/<run>.json`` under
``--results-root``. A calibration is saved as ``results/_calibration/<experiment>/<run>.json``
(on the volume too), so a table generator reading ``results/<experiment>/*.json`` never sees it.
The saved JSON is the remote run's, plus a top-level ``"remote_paths": true``: its ``config``
(``data.data_dir``, ``results_dir``, ``checkpoint_dir``) and ``checkpoint`` name files on the
volume, not on your machine. To re-run it locally, override those keys.

Commands, from the repository root (Modal reads ``pyproject.toml`` and ``uv.lock`` from the
current directory to build the image). Set up once with ``uv sync --all-groups --extra modal``
and ``uv run modal setup``::

    # 1. upload the data once (the destination directory is created by the copy)
    uv run --extra modal modal volume put attnlab data/fineweb_edu_100M /data/fineweb_edu_100M

    # 2. calibrate: about 200 steps, then tokens per second and the projected cost
    uv run --extra modal modal run scripts/modal_train.py --config configs/e1_base.yaml --calibrate

    # 3. train (config keys can be overridden, separated by spaces)
    uv run --extra modal modal run scripts/modal_train.py --config configs/e1_base.yaml \\
        --overrides "model.mixer=gqa model.n_kv_heads=2 run=gqa_rope_seed0"

Rules.

* Every paid run, the calibration included, waits for the owner's approval of its price. This
  script never decides that; it is only the thing that is run after the approval.
* Never set a mixer ``impl`` (``--overrides model.impl=...``) for a throughput comparison: every
  softmax-family arm runs ``impl=reference`` so the speed columns compare the same softmax. The
  result records ``metrics.softmax_impls`` and the calibration report repeats it.
* A real run needs ``train.checkpoint_every`` between 1 and ``max_steps - 1`` (the launcher
  refuses otherwise): with no periodic checkpoint a retry would restart at step 0 and bill the
  run again. A calibration sets it to 0 on purpose, since it is short and never retried.
* Remote paths win: ``data.data_dir``, ``results_dir``, ``checkpoint_dir``, ``resume_from`` and
  ``train.device`` are set last and replace whatever was passed for them.
* ``--allow-dirty`` runs an uncommitted tree anyway (for a smoke test only); the result then
  records ``git_dirty: true``, and the commit it names does not describe the code that ran.
* A run name can be used once per volume: the result file on the volume is never overwritten, so
  a second calibration needs ``--overrides "run=<another name>"``.
"""

import json
import posixpath
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

import modal

from attnlab.train.calibrate import (
    MODAL_H100_USD_PER_S,
    calibration_overrides,
    project_cost,
    steady_tokens_per_s,
)
from attnlab.train.config import RunConfig, load_config
from attnlab.train.loop import DivergedError, train
from attnlab.train.results import git_info, result_path, validate_run_result

APP_NAME = "attnlab"
VOLUME_NAME = "attnlab"
MOUNT = "/vol"
GPU = "H100"  # the GPU the price in attnlab.train.calibrate is for
REMOTE_DEVICE = "cuda"
TRAIN_TIMEOUT_S = 90 * 60  # one attempt of a training run (an E1 run is minutes to under an hour)
TRAIN_RETRIES = 2
CALIBRATE_TIMEOUT_S = 30 * 60  # one attempt of a calibration (about 200 steps)
CALIBRATE_RETRIES = 0
CALIBRATION_DIR = "_calibration"  # under results/: never globbed by results/<experiment>/*.json

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

# The locked dependencies (uv.lock), without the dev group, then this repository's package.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_sync(extra_options="--no-dev")
    .add_local_python_source("attnlab")
)


# What the projected cost leaves out: it is training time at the H100 rate, nothing else.
EXCLUDES = [
    "container start-up",
    "evaluation",
    "checkpointing",
    "retries",
    "CPU/memory charges",
]


def worst_case_usd(timeout_s: int, retries: int) -> float:
    """The most one launch can bill: every attempt (1 + ``retries``) running to its timeout."""
    return (1 + retries) * timeout_s * MODAL_H100_USD_PER_S


def remote_overrides(data: str, mount: str = MOUNT) -> list[str]:
    """The overrides that put every path of a remote run on the volume mounted at ``mount``.

    ``data`` is the name of a dataset directory under ``<mount>/data``. ``resume_from=latest``
    makes a retried run continue from its newest checkpoint (a fresh start when there is none).
    """
    if not data or data in (".", "..") or "/" in data or "\\" in data:
        raise ValueError(f"data must be the name of a directory under {mount}/data, got {data!r}")
    return [
        f"data.data_dir={mount}/data/{data}",
        f"results_dir={mount}/results",
        f"checkpoint_dir={mount}/checkpoints",
        "resume_from=latest",
        f"train.device={REMOTE_DEVICE}",
    ]


def _run(config_yaml: str, overrides: list[str], git: dict[str, Any]) -> dict[str, Any]:
    """Train the run ``config_yaml`` + ``overrides`` describe and return its result JSON.

    ``git`` is the commit the launcher read; the container has no ``.git``. The volume is
    committed after every checkpoint (so a retry finds it) and once more at the end.

    A failure that a retry cannot fix is returned, not raised, so Modal does not retry it:
    ``{"status": "failed", "reason": <text>, "step": <update or None>}``. These are a diverged
    run, a result file already on the volume, and a ``ValueError``, ``FileExistsError`` or
    ``FileNotFoundError`` (a config, data or checkpoint problem). Anything else, such as a
    preemption, an out-of-memory error or a network error, is raised and retried.
    """
    try:
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "config.yaml"
            config_path.write_text(config_yaml, encoding="utf-8")
            cfg = load_config(config_path, overrides)
        target = result_path(cfg)
        if target.exists():  # train() refuses too; saying so first costs nothing
            raise FileExistsError(
                f"result file {target} is already on the volume; choose a different run name"
            )

        def commit_volume(_: Path) -> None:
            volume.commit()

        result = train(cfg, on_checkpoint=commit_volume, git=git)
    except DivergedError as exc:
        return _failed(exc, exc.step)
    except (ValueError, FileExistsError, FileNotFoundError) as exc:
        return _failed(exc, None)
    volume.commit()
    obj: dict[str, Any] = json.loads(result.read_text(encoding="utf-8"))
    return obj


@app.function(
    image=image,
    gpu=GPU,
    volumes={MOUNT: volume},
    timeout=TRAIN_TIMEOUT_S,
    retries=modal.Retries(max_retries=TRAIN_RETRIES, initial_delay=10.0),
)
def train_remote(config_yaml: str, overrides: list[str], git: dict[str, Any]) -> dict[str, Any]:
    """The training run on one H100: up to ``1 + TRAIN_RETRIES`` attempts of ``TRAIN_TIMEOUT_S``."""
    return _run(config_yaml, overrides, git)


@app.function(
    image=image,
    gpu=GPU,
    volumes={MOUNT: volume},
    timeout=CALIBRATE_TIMEOUT_S,
    retries=CALIBRATE_RETRIES,
)
def calibrate_remote(config_yaml: str, overrides: list[str], git: dict[str, Any]) -> dict[str, Any]:
    """The calibration run: one attempt of at most ``CALIBRATE_TIMEOUT_S``, never retried."""
    return _run(config_yaml, overrides, git)


def _failed(exc: Exception, step: int | None) -> dict[str, Any]:
    """The structured failure :func:`train_remote` returns for an error a retry cannot fix."""
    return {"status": "failed", "reason": f"{type(exc).__name__}: {exc}", "step": step}


def _on_volume(path: str) -> bool:
    """Whether ``path`` is inside the volume's mount point (``..`` segments resolved)."""
    return posixpath.normpath(path).startswith(posixpath.normpath(MOUNT) + "/")


def _local_result(cfg: RunConfig, results_root: str, calibrate: bool = False) -> Path:
    """Where the launcher saves a run's result; a calibration goes under ``_calibration``."""
    parts = ("results", CALIBRATION_DIR) if calibrate else ("results",)
    return Path(results_root).joinpath(*parts, cfg.experiment, f"{cfg.run}.json")


def check_launch(
    config: str, overrides: list[str], results_root: str, calibrate: bool = False
) -> RunConfig:
    """Everything that can be refused without a remote call; returns the parsed config.

    ``load_config`` raises ``ValueError`` for an unknown key, a wrong type or a missing
    required key; ``init_from`` must be a path on the volume (a local checkpoint does not exist
    in the container); a real run needs ``train.checkpoint_every`` between 1 and
    ``max_steps - 1`` (without periodic checkpoints a retry restarts from step 0; a calibration
    is exempt); and the local result file must not exist yet, so the run is not paid for only
    to be refused when its result comes back.
    """
    cfg = load_config(Path(config), overrides)
    if cfg.init_from is not None and not _on_volume(cfg.init_from):
        raise ValueError(
            f"init_from={cfg.init_from!r} is not on the volume: the remote run cannot see local "
            f"files. Upload the checkpoint to the volume and pass a path under {MOUNT}/"
        )
    every, steps = cfg.train.checkpoint_every, cfg.train.max_steps
    if not calibrate and (every == 0 or every >= steps):
        raise ValueError(
            f"train.checkpoint_every={every} with train.max_steps={steps} writes no periodic "
            "checkpoint, so a retry after a preemption or timeout would restart at step 0 and "
            "pay for the run again (up to 3 times). Set train.checkpoint_every between 1 and "
            f"{steps - 1}"
        )
    target = _local_result(cfg, results_root, calibrate)
    if target.exists():
        raise FileExistsError(
            f"result file {target} already exists and would be overwritten; "
            "choose a different run name (or remove the file if the old run is disposable)"
        )
    return cfg


@app.local_entrypoint()
def main(
    config: str,
    overrides: str = "",
    data: str = "fineweb_edu_100M",
    calibrate: bool = False,
    calibrate_steps: int = 200,
    token_budget: int = 0,
    allow_dirty: bool = False,
    results_root: str = ".",
) -> dict[str, Any]:
    """Launch one remote run (or a calibration) and write its result under ``results_root``.

    ``overrides`` is a space-separated list of ``dotted.key=value`` config overrides. With
    ``calibrate`` the run is shortened to ``calibrate_steps`` updates and renamed
    ``<run>_calibrate``, and the return value is a report: steady tokens per second, the
    projected training cost of ``token_budget`` tokens (``0``, the default, means the config's
    own budget: ``max_steps`` x tokens per update), the mixer, the softmax implementations and
    the GPU's name. The projection covers training time only; start-up, evaluation,
    checkpointing, retries and Modal's CPU and memory charges are not in it. It prices the one
    mixer the config names: a recurrent arm runs slower pure-PyTorch kernels, so calibrate each
    mixer family separately before pricing a sweep.
    """
    config_yaml = Path(config).read_text(encoding="utf-8")
    git = git_info()
    if git["commit"] == "unknown":
        raise ValueError("cannot pin a commit: this is not a git checkout (git rev-parse failed)")
    if git["dirty"] and not allow_dirty:
        raise ValueError(
            "the working tree has uncommitted changes, so the commit would not describe the code "
            "that runs. Commit them, or pass --allow-dirty for a smoke test"
        )

    chosen = overrides.split()
    base = load_config(Path(config), chosen)  # the run as asked for, before any calibration edit
    if calibrate:
        chosen += calibration_overrides(base.run, calibrate_steps)
    chosen += remote_overrides(data, MOUNT)  # last, so the remote paths win
    if calibrate:  # a calibration's result stays out of results/<experiment>/ on the volume too
        chosen.append(f"results_dir={MOUNT}/results/{CALIBRATION_DIR}")
    cfg = check_launch(config, chosen, results_root, calibrate)

    remote = calibrate_remote if calibrate else train_remote
    result = remote.remote(config_yaml, chosen, git)

    if result.get("status") == "failed":
        step = result["step"]
        where = "before the first update" if step is None else f"at update {step}"
        print(
            f"remote run {cfg.experiment}/{cfg.run} failed {where}: {result['reason']}",
            file=sys.stderr,
        )
        raise SystemExit(1)
    validate_run_result(result)
    saved = {**result, "remote_paths": True}  # its config and checkpoint paths are on the volume
    validate_run_result(saved)
    target = _local_result(cfg, results_root, calibrate)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as handle:  # "x": never overwrite
        handle.write(json.dumps(saved, indent=2, allow_nan=False) + "\n")
    print(f"result written to {target}")

    if not calibrate:
        return saved
    tokens_per_s = steady_tokens_per_s(result, skip_steps=calibrate_steps // 4)
    if token_budget <= 0:  # the config's own budget, from the run as asked for (not shortened)
        token_budget = (
            base.train.max_steps * base.train.grad_accum * base.data.batch_size * base.data.seq_len
        )
    report = {
        "mixer": base.model.mixer,  # the throughput is this mixer's only
        "tokens_per_s": tokens_per_s,
        "projected": asdict(project_cost(token_budget, tokens_per_s)),
        "softmax_impls": result["metrics"]["softmax_impls"],
        "device_name": result["metrics"]["device_name"],
        "excludes": EXCLUDES,
    }
    print(json.dumps(report, indent=2))
    return report
