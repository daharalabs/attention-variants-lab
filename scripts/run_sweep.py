"""Run the E1 proxy sweep on this machine: resumable, one training subprocess per run.

The arms, the learning-rate grid and the seeds come from ``configs/e1_arms.yaml``; the two
scales are ``configs/e1_proxy_s.yaml`` (``--scale s``) and ``configs/e1_proxy_m.yaml``
(``--scale m``). From the repository root::

    # 1. Proxy-S LR sweep: each family's representative x each grid LR, seed 0
    caffeinate -i uv run python scripts/run_sweep.py --scale s --phase lr
    # 2. pick each family's LR and run every arm x seed
    caffeinate -i uv run python scripts/run_sweep.py --scale s --phase seeds
    # 3. the rank-stability check: the proxy_m_arms at Proxy-M
    caffeinate -i uv run python scripts/run_sweep.py --scale m --phase seeds

``--arms a,b`` narrows a phase to those arms (in phase ``lr`` they must be representatives);
``--dry-run`` prints the runs and their commands and writes nothing. ``caffeinate -i`` keeps a
Mac from sleeping through the sweep.

Each run is ``python -m attnlab.train ... --resume latest`` named ``<arm>_lr<lr>_seed<seed>``,
so the sweep can be stopped and started again at any time: a run with a result file is
skipped, an interrupted one continues from its last checkpoint. Phase ``seeds`` runs the
scale's seeds (``seeds.s``, ``seeds.m``; an arm's own ``seeds`` replace them: a list at every
scale, a mapping such as ``{s: [0, 1, 2]}`` only at the scales it names), all arms of one
seed before the next, with the slow ``run_last`` arms after everything else. Files, under
``--results-root`` (default: the repository root; a relative path is relative to it)::

    results/<experiment>/<run>.json          what training wrote
    results/<experiment>/failed/<run>.json   why a run failed ("diverged" or "failed")
    results/<experiment>/lr_choice.json      the LR picked for each family
    logs/<experiment>/<run>.log              the run's stdout and stderr (git-ignored)
    checkpoints/<experiment>/<run>/          checkpoints, launch.json, run.lock (git-ignored)

Once a run has its result, the runner deletes its periodic ``step_<n>.pt`` files and rewrites
``final.pt`` to the weights, config and step only, which is what evaluation and ``init_from``
load. That leaves about a third of one checkpoint per run on disk. A slimmed checkpoint cannot
be resumed from: to train a finished run again, delete its result and its checkpoint directory.

Phase ``seeds`` picks each family's LR with the lowest ``metrics.final_val_loss`` of its
representative's LR runs. It never picks from an incomplete grid: a missing or failed run is
an error that names it, and so is a diverged one unless ``--exclude-diverged`` is given, which
chooses among the finished runs and lists the diverged LRs in ``lr_choice.json``. Proxy-M is
not swept: it takes the Proxy-S choice x (d_model of S / d_model of M).

The runner refuses to start, or to launch the next run, when the git tree has uncommitted
changes outside ``results/`` and ``logs/``, so each result's ``git_commit`` describes the code
that made it. An interrupted run is only resumed at the commit that started it, which
``launch.json`` records; after any new commit, a results commit included, delete the run's
checkpoint directory to train it from scratch. ``run.lock`` is held (``flock``) while a run is
trained or tidied, by the runner and by the training process it starts, so two sweeps, or a
sweep and an orphaned training process, never work on one run at once.

An existing result is only trusted if its config is the one planned now, its
``data_meta_sha256`` is that of the data on disk and it was made from a clean tree; otherwise it
is reported as failed and left in place (delete it and the run's checkpoint directory to train
it again). One made at another commit is used, with a warning. A run recorded as diverged is
not launched again until its record is deleted, and ``--exclude-diverged`` only honours a
record made with the planned config at the current commit.

Smoke tests only: ``--max-steps N`` shortens every run and ``--allow-dirty`` skips the
clean-tree check. Either one adds ``_smoke`` to the experiment name, so a smoke result can
never be skipped over, or chosen from, by a real sweep.

Exit status: 0 when every planned run has a result, 1 when a run failed or the sweep stopped,
2 when nothing could be planned (dirty tree, missing LR runs, bad arguments).
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import fcntl
import json
import math
import os
import pickle
import re
import shlex
import subprocess
import sys
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import yaml

import attnlab.attention  # noqa: F401  (imports every mixer module, which registers it)
from attnlab.data.shards import meta_sha256
from attnlab.models.config import ModelConfig
from attnlab.models.decoder import DecoderLM
from attnlab.train.checkpoint import slim_checkpoint
from attnlab.train.config import RunConfig, load_config
from attnlab.train.results import git_info, validate_run_result

ROOT = Path(__file__).resolve().parents[1]
ARMS_FILE = ROOT / "configs" / "e1_arms.yaml"
SCALE_CONFIGS = {
    "s": Path("configs/e1_proxy_s.yaml"),
    "m": Path("configs/e1_proxy_m.yaml"),
}
FAMILIES = ("softmax", "window", "latent", "sparse", "recurrent")
PROXY_M_LR_RULE = "proxy_s_lr_x_width_ratio"
LR_PHASE_SEED = 0
SMOKE_SUFFIX = "_smoke"
FFN_STEP = 64
# Config keys that say where a run's files are or which machine ran it, not what was trained.
_WHERE_KEYS = frozenset({"results_dir", "checkpoint_dir", "resume_from", "train.device"})

# (command, log file, descriptor of the run's held lock, which the child inherits) -> exit code
Launcher = Callable[[list[str], Path, int], int]


class RunLocked(RuntimeError):
    """Another process holds a run's lock."""


@dataclass(frozen=True)
class Arm:
    """One E1 arm: its name in run names, its family and its config overrides.

    The arm's own seeds are ``seeds``, one list for every scale, or ``scale_seeds``, ``(scale,
    list)`` pairs for the scales they name. A scale with neither runs the scale's list.
    """

    name: str
    family: str
    overrides: tuple[str, ...]
    seeds: tuple[int, ...] | None = None
    scale_seeds: tuple[tuple[str, tuple[int, ...]], ...] = ()


@dataclass(frozen=True)
class SweepPlan:
    """What ``configs/e1_arms.yaml`` says."""

    arms: tuple[Arm, ...]
    lr_grid: tuple[float, ...]  # Proxy-S
    lr_representative: dict[str, str]
    seeds: dict[str, tuple[int, ...]]  # per scale
    proxy_m_arms: tuple[str, ...]
    run_last: tuple[str, ...]  # slow arms, run at the end of a phase, in this order

    def arm_seeds(self, arm: Arm, scale: str) -> tuple[int, ...]:
        if arm.seeds is not None:
            return arm.seeds
        return dict(arm.scale_seeds).get(scale, self.seeds[scale])

    def arm(self, name: str) -> Arm:
        for arm in self.arms:
            if arm.name == name:
                return arm
        raise ValueError(f"unknown arm {name!r}; arms: {[a.name for a in self.arms]}")


@dataclass(frozen=True)
class Run:
    """One training run of the sweep."""

    arm: Arm
    lr: float
    seed: int

    @property
    def name(self) -> str:
        return f"{self.arm.name}_lr{format_lr(self.lr)}_seed{self.seed}"


@dataclass(frozen=True)
class Sweep:
    """One scale's sweep: which config it trains and where its files go.

    ``config`` and ``root`` may be relative to the repository root, which is where the training
    subprocess runs; keeping them relative keeps local directory names out of the results.
    """

    config: Path
    root: Path = Path(".")
    max_steps: int | None = None
    smoke: bool = False

    def base(self) -> RunConfig:
        return load_config(ROOT / self.config)

    @property
    def experiment(self) -> str:
        return self.base().experiment + (SMOKE_SUFFIX if self.smoke else "")

    def overrides(self, run: Run) -> list[str]:
        out = substitute(run.arm.overrides, self.base().model)
        out += [f"optim.lr={run.lr!r}", f"seed={run.seed}", f"run={run.name}"]
        if self.smoke:
            out.append(f"experiment={self.experiment}")
        if self.max_steps is not None:
            out.append(f"train.max_steps={self.max_steps}")
        if self.root != Path("."):
            out.append(f"results_dir={self.root / 'results'}")
            out.append(f"checkpoint_dir={self.root / 'checkpoints'}")
        return out

    def command(self, run: Run) -> list[str]:
        return [
            sys.executable,
            "-m",
            "attnlab.train",
            "--config",
            str(self.config),
            "--set",
            *self.overrides(run),
            "--resume",
            "latest",
        ]

    def expected_config(self, run: Run) -> dict[str, Any]:
        """The config the run's result JSON must record."""
        return load_config(ROOT / self.config, self.overrides(run)).to_dict()

    def results_dir(self) -> Path:
        return ROOT / self.root / "results" / self.experiment

    def result_file(self, run: Run) -> Path:
        return self.results_dir() / f"{run.name}.json"

    def failure_file(self, run: Run) -> Path:
        return self.results_dir() / "failed" / f"{run.name}.json"

    def log_file(self, run: Run) -> Path:
        return ROOT / self.root / "logs" / self.experiment / f"{run.name}.log"

    def checkpoint_dir(self, run: Run) -> Path:
        return ROOT / self.root / "checkpoints" / self.experiment / run.name


@dataclass
class Summary:
    """What happened to each planned run."""

    done: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)  # (run, what and where)
    not_run: list[str] = field(default_factory=list)
    stopped: str | None = None

    def text(self) -> str:
        lines = [f"done: {len(self.done)}", *(f"  {name}" for name in self.done)]
        lines += [f"skipped (result exists): {len(self.skipped)}"]
        lines += [f"  {name}" for name in self.skipped]
        lines += [f"failed: {len(self.failed)}"]
        lines += [f"  {name}: {why}" for name, why in self.failed]
        if self.stopped is not None:
            lines.append(f"stopped, {len(self.not_run)} run(s) not started: {self.stopped}")
        return "\n".join(lines)


# --- the plan --------------------------------------------------------------------------------


def load_plan(path: Path = ARMS_FILE) -> SweepPlan:
    """Read and check the arm list and sweep plan; raise ``ValueError`` if it is inconsistent."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    arms = tuple(_load_arm(a, path.name) for a in raw["arms"])
    plan = SweepPlan(
        arms=arms,
        lr_grid=tuple(float(lr) for lr in raw["lr_grid"]["s"]),
        lr_representative=dict(raw["lr_representative"]),
        seeds={
            scale: _seed_list(raw["seeds"][scale], f"{path.name}: seeds.{scale}")
            for scale in SCALE_CONFIGS
        },
        proxy_m_arms=tuple(raw["proxy_m_arms"]),
        run_last=tuple(raw["run_last"]),
    )
    names = [a.name for a in arms]
    if len(set(names)) != len(names):
        raise ValueError(f"{path.name}: arm names must be unique")
    unknown = sorted({a.family for a in arms} - set(FAMILIES))
    if unknown:
        raise ValueError(f"{path.name}: unknown families {unknown}; families: {list(FAMILIES)}")
    for family in sorted({a.family for a in arms}):
        rep = plan.lr_representative.get(family)
        if rep is None or plan.arm(rep).family != family:
            raise ValueError(f"{path.name}: family {family!r} needs a representative of its own")
    for name in (*plan.proxy_m_arms, *plan.run_last):
        plan.arm(name)
    if len(set(plan.run_last)) != len(plan.run_last):
        raise ValueError(f"{path.name}: run_last names an arm twice")
    if len({format_lr(lr) for lr in plan.lr_grid}) != len(plan.lr_grid) or not plan.lr_grid:
        raise ValueError(f"{path.name}: lr_grid.s must hold distinct learning rates")
    if raw["proxy_m_lr_rule"] != PROXY_M_LR_RULE:
        raise ValueError(f"{path.name}: the only proxy_m_lr_rule is {PROXY_M_LR_RULE!r}")
    return plan


def _seed_list(value: Any, where: str) -> tuple[int, ...]:
    if not isinstance(value, list) or not value or len(set(value)) != len(value):
        raise ValueError(f"{where}: a seed list must be a non-empty list of distinct seeds")
    return tuple(value)


def _load_arm(raw: dict[str, Any], file: str) -> Arm:
    """One entry of ``arms``; its ``seeds`` may be a list or a mapping from scale to list."""
    name, family, overrides = raw["name"], raw["family"], tuple(raw["overrides"])
    if "seeds" not in raw:
        return Arm(name, family, overrides)
    seeds, where = raw["seeds"], f"{file}: arm {name!r} seeds"
    if not isinstance(seeds, dict):
        return Arm(name, family, overrides, _seed_list(seeds, where))
    unknown = [scale for scale in seeds if scale not in SCALE_CONFIGS]
    if unknown or not seeds:
        raise ValueError(
            f"{where}: a mapping needs keys from {list(SCALE_CONFIGS)}, got {list(seeds)}"
        )
    per_scale = tuple(
        (scale, _seed_list(values, f"{where}.{scale}")) for scale, values in seeds.items()
    )
    return Arm(name, family, overrides, scale_seeds=per_scale)


def format_lr(lr: float) -> str:
    """``0.002`` -> ``"2e-3"``: up to four significant digits, safe in a file name."""
    mantissa, exponent = f"{lr:.3e}".split("e")
    return f"{mantissa.rstrip('0').rstrip('.')}e{int(exponent)}"


def half_heads(n_heads: int) -> int:
    return max(1, n_heads // 2)


def _non_embedding_params(cfg: ModelConfig) -> int:
    with torch.device("meta"):  # shapes only: nothing is allocated or initialised
        return DecoderLM(cfg).num_non_embedding_params()


def ffn_matched_mqa(model: ModelConfig) -> int:
    """The ``ffn_hidden`` (a multiple of 64) at which MHA is closest in size to MQA.

    Sizes are non-embedding parameter counts of built models, MQA at the model's own FFN size.
    A tie goes to the smaller FFN.
    """
    mha = dataclasses.replace(model, mixer="mha", mixer_kwargs={})
    target = _non_embedding_params(dataclasses.replace(mha, mixer="mqa", n_kv_heads=1))
    largest = -(-mha.resolved_ffn_hidden() // FFN_STEP) * FFN_STEP
    return min(
        range(FFN_STEP, largest + 1, FFN_STEP),
        key=lambda h: (
            abs(_non_embedding_params(dataclasses.replace(mha, ffn_hidden=h)) - target),
            h,
        ),
    )


def substitute(overrides: Sequence[str], model: ModelConfig) -> list[str]:
    """Fill the ``{half_heads}`` and ``{ffn_matched_mqa}`` templates from the scale's model."""
    out = []
    for item in overrides:
        if "{half_heads}" in item:
            item = item.replace("{half_heads}", str(half_heads(model.n_heads)))
        if "{ffn_matched_mqa}" in item:
            item = item.replace("{ffn_matched_mqa}", str(ffn_matched_mqa(model)))
        if re.search(r"\{[a-z_]+\}", item):
            raise ValueError(f"unknown template in override {item!r}")
        out.append(item)
    return out


def select_arms(plan: SweepPlan, scale: str, names: Sequence[str] | None) -> list[Arm]:
    """The arms of a scale (all at ``s``, ``proxy_m_arms`` at ``m``), narrowed to ``names``."""
    allowed = [a.name for a in plan.arms] if scale == "s" else list(plan.proxy_m_arms)
    if names is None:
        return [plan.arm(name) for name in allowed]
    for name in names:
        plan.arm(name)  # unknown names are an error
        if name not in allowed:
            raise ValueError(f"arm {name!r} is not one of the Proxy-M arms: {allowed}")
    return [plan.arm(name) for name in allowed if name in names]


def lr_runs(plan: SweepPlan, names: Sequence[str] | None = None) -> list[Run]:
    """The LR phase: each family's representative x each grid LR, seed 0."""
    reps = [plan.lr_representative[f] for f in FAMILIES if f in plan.lr_representative]
    reps.sort(key=lambda rep: _slowness(plan, rep))  # a slow representative goes last
    for name in names or []:
        if name not in reps:
            raise ValueError(
                f"arm {name!r} is not an LR representative; phase 'lr' runs only {reps}"
            )
    return [
        Run(plan.arm(rep), lr, LR_PHASE_SEED)
        for rep in reps
        if names is None or rep in names
        for lr in plan.lr_grid
    ]


def _slowness(plan: SweepPlan, name: str) -> int:
    """Sort key that moves the ``run_last`` arms behind every other one, in their listed order."""
    return plan.run_last.index(name) + 1 if name in plan.run_last else 0


def seed_runs(
    plan: SweepPlan, scale: str, arms: Sequence[Arm], choice: dict[str, Any]
) -> list[Run]:
    """The seeds phase: every arm x its seeds at its family's LR.

    All arms of one seed run before the next seed, so a whole single-seed picture comes first;
    the ``run_last`` arms run after all of that, each with its seeds together.
    """
    seeds = sorted({s for arm in arms for s in plan.arm_seeds(arm, scale)})
    runs = [
        Run(arm, choice[arm.family]["lr"], seed)
        for seed in seeds
        for arm in arms
        if seed in plan.arm_seeds(arm, scale)
    ]
    return sorted(runs, key=lambda run: _slowness(plan, run.arm.name))  # stable


# --- reading results --------------------------------------------------------------------------


def _first_mismatch(planned: Any, found: Any, key: str = "") -> str | None:
    """The dotted key at which a result's config differs from the planned one, else ``None``."""
    if isinstance(planned, dict) and isinstance(found, dict):
        for name in sorted(set(planned) | set(found)):
            dotted = f"{key}.{name}" if key else name
            if dotted in _WHERE_KEYS:
                continue
            if name not in planned or name not in found:
                return dotted
            inner = _first_mismatch(planned[name], found[name], dotted)
            if inner is not None:
                return inner
        return None
    return None if planned == found else key


def data_sha256(planned: dict[str, Any]) -> str | None:
    """The ``data_meta_sha256`` a run of the ``planned`` config would record if trained now."""
    data_dir = planned["data"]["data_dir"]
    return None if data_dir is None else meta_sha256(ROOT / data_dir)


def result_problem(path: Path, planned: dict[str, Any], *, allow_dirty: bool) -> str | None:
    """Why the result file at ``path`` cannot stand for the planned run; ``None`` if it can.

    A usable result made at another commit than ``HEAD`` draws a warning, not a problem.
    """
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
        validate_run_result(result)
    except ValueError as exc:
        return f"not a valid result file: {exc}"
    differs = _first_mismatch(json.loads(json.dumps(planned)), result["config"])
    if differs is not None:
        return f"stale result: config key {differs!r} differs from the planned run"
    try:
        current_data = data_sha256(planned)
    except OSError as exc:
        return f"cannot read the data to check the result against: {exc}"
    if result["data_meta_sha256"] != current_data:
        return "stale result: it was trained on other data (data_meta_sha256 differs)"
    if result["git_dirty"] and not allow_dirty:
        return "the result was made from a dirty tree (git_dirty is true)"
    if not math.isfinite(result["metrics"]["final_val_loss"]):
        return "metrics.final_val_loss is not finite"
    head = git_info(ROOT)["commit"]
    if result["git_commit"] != head:
        print(
            f"warning: {result['run']}: the result was made at commit {result['git_commit']}, "
            f"HEAD is {head}",
            file=sys.stderr,
            flush=True,
        )
    return None


def _read_record(path: Path) -> dict[str, Any] | None:
    """The failure record at ``path``, or ``None`` if there is none."""
    if not path.is_file():
        return None
    record: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return record


def record_problem(record: dict[str, Any], planned: dict[str, Any], commit: str) -> str | None:
    """Why a failure record no longer applies to the planned run; ``None`` if it does."""
    if "config" not in record:
        return "the record holds no config"
    differs = _first_mismatch(json.loads(json.dumps(planned)), record["config"])
    if differs is not None:
        return f"config key {differs!r} differs from the planned run"
    if record.get("git_commit") != commit:
        return f"it was made at commit {record.get('git_commit')}, HEAD is {commit}"
    return None


def _redo_hint(sweep: Sweep, run: Run) -> str:
    """How to get a finished run trained again."""
    return f"to train it again delete {sweep.result_file(run)} and {sweep.checkpoint_dir(run)}"


def choose_lr(
    plan: SweepPlan,
    sweep: Sweep,
    needed: Sequence[str],
    *,
    exclude_diverged: bool = False,
    allow_dirty: bool = False,
) -> dict[str, Any]:
    """Each family's best Proxy-S LR, from the representative's LR-phase results.

    Returns ``family -> {lr, val_loss: {lr: loss}, at_grid_edge, representative, diverged}``
    for every family whose grid is complete. A family in ``needed`` whose grid is not complete
    raises ``ValueError`` naming each run that is missing, failed, stale or diverged (with
    ``exclude_diverged``, diverged runs are left out of the choice instead). The lowest
    ``metrics.final_val_loss`` wins; a tie goes to the smaller LR.
    """
    choice: dict[str, Any] = {}
    problems: list[str] = []
    head = git_info(ROOT)["commit"]
    for family in FAMILIES:
        if family not in plan.lr_representative:
            continue
        rep = plan.arm(plan.lr_representative[family])
        losses: dict[float, float] = {}
        diverged: list[str] = []
        bad: list[str] = []
        for lr in plan.lr_grid:
            run = Run(rep, lr, LR_PHASE_SEED)
            path = sweep.result_file(run)
            if path.is_file():
                why = result_problem(path, sweep.expected_config(run), allow_dirty=allow_dirty)
                if why is None:
                    result = json.loads(path.read_text(encoding="utf-8"))
                    losses[lr] = float(result["metrics"]["final_val_loss"])
                else:
                    bad.append(f"{run.name}: {why}; {_redo_hint(sweep, run)}")
                continue
            record = _read_record(sweep.failure_file(run))
            if record is None:
                bad.append(f"{run.name}: missing")
            elif record["status"] != "diverged":
                bad.append(f"{run.name}: failed, see {sweep.log_file(run)}")
            elif outdated := record_problem(record, sweep.expected_config(run), head):
                bad.append(
                    f"{run.name}: its diverged record is outdated ({outdated}) and is not used; "
                    f"delete {sweep.failure_file(run)} and {sweep.checkpoint_dir(run)}, then run "
                    "--phase lr again"
                )
            else:
                diverged.append(format_lr(lr))
                if not exclude_diverged:
                    bad.append(f"{run.name}: diverged (--exclude-diverged chooses without it)")
        if not losses and not bad:
            bad.append(f"{rep.name}: every LR of the grid diverged")
        if bad:
            if family in needed:
                problems += bad
            continue
        best = min(losses, key=lambda lr: (losses[lr], lr))
        choice[family] = {
            "lr": best,
            "val_loss": {format_lr(lr): loss for lr, loss in losses.items()},
            "at_grid_edge": best in (min(plan.lr_grid), max(plan.lr_grid)),
            "representative": rep.name,
            "diverged": diverged,
        }
    if problems:
        raise ValueError(
            f"cannot choose a learning rate from {sweep.results_dir()}:\n  " + "\n  ".join(problems)
        )
    return choice


def scale_choice(choice: dict[str, Any], factor: float) -> dict[str, Any]:
    """The Proxy-M choice: each Proxy-S LR times ``factor``, keeping the S LR beside it."""
    return {
        family: {**entry, "lr": entry["lr"] * factor, "proxy_s_lr": entry["lr"]}
        for family, entry in choice.items()
    }


def _write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


# --- running ----------------------------------------------------------------------------------


def check_clean(allow_dirty: bool) -> str:
    """Refuse a tree whose commit does not describe the code a run would execute.

    Returns the commit.
    """
    git = git_info(ROOT)
    if git["commit"] == "unknown":
        raise ValueError("cannot pin a commit: this is not a git checkout (git rev-parse failed)")
    if git["dirty"] and not allow_dirty:
        raise ValueError(
            "the working tree has uncommitted changes outside results/ and logs/, so a result's "
            "git_commit would not describe the code that made it. Commit them, or pass "
            "--allow-dirty for a smoke test"
        )
    return str(git["commit"])


@contextlib.contextmanager
def run_lock(directory: Path) -> Iterator[int]:
    """Hold ``<directory>/run.lock`` with ``flock``; yield its file descriptor.

    The kernel drops the lock once every process holding the descriptor is gone, so there is
    no stale lock to clean up, and a training subprocess that inherited the descriptor keeps
    the run locked even if the runner dies. The file itself is left in place. Raises
    :class:`RunLocked` if another process holds it.
    """
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "run.lock"
    handle = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            holder = path.read_text(encoding="utf-8").strip() or "unknown"
            raise RunLocked(
                f"another process is working on this run (it holds {path}; started by runner "
                f"PID {holder}). It may be a training process that outlived its sweep"
            ) from None
        os.ftruncate(handle, 0)
        os.write(handle, f"{os.getpid()}\n".encode())
        yield handle
    finally:
        os.close(handle)


def launch(command: list[str], log: Path, lock: int) -> int:
    """Run one training subprocess from the repository root, appending its output to ``log``.

    The child inherits ``lock``, the descriptor of the run's held lock.
    """
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as handle:
        handle.write(f"=== {datetime.now(UTC).isoformat(timespec='seconds')} ===\n")
        handle.flush()
        done = subprocess.run(
            command,
            cwd=ROOT,
            stdout=handle,
            stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
            pass_fds=(lock,),
            check=False,
        )
    return done.returncode


def _record_failure(
    sweep: Sweep,
    run: Run,
    code: int,
    output: str,
    *,
    commit: str,
    planned: dict[str, Any],
) -> str:
    """Write the failure record of an attempt that left no result; return its status.

    ``output`` is what this attempt printed. The reason is the ``DivergedError`` line of the
    traceback if there is one (whatever was printed after it), else the last line. ``commit``
    and ``planned`` (the launch commit and config) let a later sweep tell whether the record
    still applies.
    """
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    diverged = [line for line in lines if re.match(r"([\w.]+\.)?DivergedError: ", line)]
    reason = (diverged or lines or ["no output"])[-1]
    status = "diverged" if diverged else "failed"
    _write_json(
        sweep.failure_file(run),
        {
            "run": run.name,
            "status": status,
            "exit_code": code,
            "reason": reason[:500],
            "git_commit": commit,
            "log": str(sweep.root / "logs" / sweep.experiment / f"{run.name}.log"),
            "config": planned,
        },
    )
    return status


def _tidy_checkpoints(sweep: Sweep, run: Run) -> None:
    """A run with its result needs no resume state: drop periodic files, slim ``final.pt``.

    A checkpoint that cannot be rewritten is left as it is, with a warning: the run is done.
    """
    directory = sweep.checkpoint_dir(run)
    for periodic in directory.glob("step_*.pt"):
        periodic.unlink()
    final = directory / "final.pt"
    if final.is_file():
        try:
            slim_checkpoint(final)
        except (OSError, RuntimeError, KeyError, pickle.UnpicklingError) as exc:
            print(f"warning: could not slim {final}: {exc}", file=sys.stderr, flush=True)


def _launch_refusal(directory: Path, commit: str) -> str | None:
    """Why the run in ``directory`` must not be launched at ``commit``; ``None`` if it may.

    A run with no checkpoint starts from step 0, and ``launch.json`` is (re)written with the
    commit. A run with checkpoints is resumed only at the commit ``launch.json`` names, so one
    result never mixes the steps of two versions of the code.
    """
    record = directory / "launch.json"
    if not any(directory.glob("*.pt")):
        _write_json(record, {"git_commit": commit})
        return None
    try:
        started = json.loads(record.read_text(encoding="utf-8"))["git_commit"]
    except (OSError, ValueError, KeyError, TypeError):
        started = None
    if started == commit:
        return None
    was = "an unknown commit (no readable launch.json)" if started is None else f"commit {started}"
    return (
        f"not resumed: its checkpoints were started at {was} and HEAD is {commit}; "
        f"delete {directory} to restart from scratch"
    )


def _run_one(
    sweep: Sweep,
    run: Run,
    summary: Summary,
    lock: int,
    position: str,
    *,
    allow_dirty: bool,
    launcher: Launcher,
) -> str | None:
    """Deal with one run while holding its lock; return why the sweep must stop, or ``None``."""
    path, log = sweep.result_file(run), sweep.log_file(run)
    record = sweep.failure_file(run)
    planned = sweep.expected_config(run)
    if path.exists():
        why = result_problem(path, planned, allow_dirty=allow_dirty)
        if why is None:
            record.unlink(missing_ok=True)
            _tidy_checkpoints(sweep, run)  # in case the sweep stopped before doing it
            summary.skipped.append(run.name)
        else:
            summary.failed.append((run.name, f"{why} ({path}); {_redo_hint(sweep, run)}"))
        return None
    earlier = _read_record(record)
    if earlier is not None and earlier["status"] == "diverged":
        outdated = record_problem(earlier, planned, git_info(ROOT)["commit"])
        note = "" if outdated is None else f". The record is outdated: {outdated}"
        summary.failed.append(
            (
                run.name,
                f"diverged on an earlier launch, not launched again; delete {record} to retry "
                f"(and {sweep.checkpoint_dir(run)} to start from step 0){note}",
            )
        )
        return None
    try:
        commit = check_clean(allow_dirty)
    except ValueError as exc:
        return str(exc)
    refusal = _launch_refusal(sweep.checkpoint_dir(run), commit)
    if refusal is not None:
        summary.failed.append((run.name, refusal))
        return None
    print(f"[{position}] {run.name} (log: {log})", flush=True)
    offset = log.stat().st_size if log.is_file() else 0
    code = launcher(sweep.command(run), log, lock)
    if code == 0 and path.is_file():
        record.unlink(missing_ok=True)
        why = result_problem(path, planned, allow_dirty=allow_dirty)
        if why is None:
            _tidy_checkpoints(sweep, run)
            summary.done.append(run.name)
        else:  # keep every checkpoint: the run may have to be looked at or resumed
            summary.failed.append(
                (run.name, f"{why} ({path}); checkpoints kept. {_redo_hint(sweep, run)}")
            )
        return None
    output = ""
    if log.is_file():
        with log.open("rb") as handle:
            handle.seek(offset)
            output = handle.read().decode("utf-8", errors="replace")
    status = _record_failure(sweep, run, code, output, commit=commit, planned=planned)
    summary.failed.append((run.name, f"{status}, exit code {code} (log: {log})"))
    return None


def execute(
    sweep: Sweep,
    runs: Sequence[Run],
    *,
    allow_dirty: bool = False,
    launcher: Launcher = launch,
) -> Summary:
    """Run every run that has no result yet, one after another; a failure does not stop it.

    Each run is handled under its lock. The clean-tree check is repeated before each launch,
    because a sweep lasts for hours and each subprocess imports the code as it is then; a tree
    that turned dirty stops the sweep.
    """
    summary = Summary()
    for index, run in enumerate(runs):
        try:
            with run_lock(sweep.checkpoint_dir(run)) as lock:
                summary.stopped = _run_one(
                    sweep,
                    run,
                    summary,
                    lock,
                    f"{index + 1}/{len(runs)}",
                    allow_dirty=allow_dirty,
                    launcher=launcher,
                )
        except RunLocked as exc:
            summary.failed.append((run.name, str(exc)))
        if summary.stopped is not None:
            summary.not_run = [r.name for r in runs[index:]]
            break
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="run_sweep.py", description="Run the E1 proxy sweep (resumable)."
    )
    parser.add_argument("--scale", choices=("s", "m"), required=True)
    parser.add_argument("--phase", choices=("lr", "seeds"), required=True)
    parser.add_argument("--arms", help="comma-separated arm names (default: all of the phase's)")
    parser.add_argument("--dry-run", action="store_true", help="print the runs; run nothing")
    parser.add_argument("--results-root", type=Path, default=Path("."))
    parser.add_argument(
        "--exclude-diverged",
        action="store_true",
        help="phase seeds: choose an LR without the diverged runs (they are listed)",
    )
    parser.add_argument("--allow-dirty", action="store_true", help="smoke tests only")
    parser.add_argument("--max-steps", type=int, help=argparse.SUPPRESS)  # smoke tests only
    args = parser.parse_args(argv)
    if args.scale == "m" and args.phase == "lr":
        parser.error(
            "Proxy-M has no LR sweep: it uses each family's Proxy-S LR x the width ratio. "
            "Run --scale s --phase lr, then --scale m --phase seeds"
        )

    smoke = args.allow_dirty or args.max_steps is not None
    names = None if args.arms is None else [n for n in args.arms.split(",") if n]
    if names == []:
        parser.error("--arms names no arm")
    sweeps = {
        scale: Sweep(config, args.results_root, args.max_steps, smoke)
        for scale, config in SCALE_CONFIGS.items()
    }
    sweep = sweeps[args.scale]
    try:
        if not args.dry_run:
            check_clean(args.allow_dirty)
        plan = load_plan()
        if args.phase == "lr":
            runs = lr_runs(plan, names)
        else:
            arms = select_arms(plan, args.scale, names)
            choice = choose_lr(
                plan,
                sweeps["s"],
                sorted({a.family for a in arms}),
                exclude_diverged=args.exclude_diverged,
                allow_dirty=args.allow_dirty,
            )
            if args.scale == "m":
                widths = [sweeps[s].base().model.d_model for s in ("s", "m")]
                choice = scale_choice(choice, widths[0] / widths[1])
            for family, entry in choice.items():
                edge = " (at the edge of the grid)" if entry["at_grid_edge"] else ""
                if entry["diverged"]:
                    edge += f" (diverged and left out: {', '.join(entry['diverged'])})"
                print(f"LR {family}: {format_lr(entry['lr'])}{edge}")
            if not args.dry_run:
                _write_json(sweep.results_dir() / "lr_choice.json", choice)
            runs = seed_runs(plan, args.scale, arms, choice)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        for run in runs:
            exists = " (result exists: would be skipped)" if sweep.result_file(run).exists() else ""
            print(f"{run.name}{exists}\n  {shlex.join(sweep.command(run))}")
        print(f"{len(runs)} planned run(s); nothing was run")
        return 0

    summary = execute(sweep, runs, allow_dirty=args.allow_dirty)
    print(summary.text())
    return 1 if summary.failed or summary.stopped else 0


if __name__ == "__main__":
    raise SystemExit(main())
