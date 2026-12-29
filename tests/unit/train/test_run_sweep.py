"""Tests for ``scripts/run_sweep.py``: the planning, LR choice and skip logic, without training.

Result files are written by hand under ``tmp_path`` and the training subprocess is replaced by
a fake launcher.
"""

from __future__ import annotations

import dataclasses
import fcntl
import hashlib
import importlib.util
import json
import os
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch
import yaml

from attnlab.train.results import validate_run_result

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
CLEAN = {"commit": "c0ffee", "dirty": False}
DATA_SHA = "d" * 64  # what the data on disk hashes to; CI has no data/ directory
TEST_GRID = (1e-3, 2e-3, 4e-3)


@pytest.fixture
def run_sweep(monkeypatch: pytest.MonkeyPatch) -> Iterator[ModuleType]:
    """The script as a module, with a clean tree whatever the checkout's state is."""
    spec = importlib.util.spec_from_file_location("run_sweep", ROOT / "scripts" / "run_sweep.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "run_sweep", module)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "git_info", lambda *a, **k: dict(CLEAN))
    # kept under another name for the test of the function itself
    monkeypatch.setattr(module, "real_data_sha256", module.data_sha256, raising=False)
    monkeypatch.setattr(module, "data_sha256", lambda planned: DATA_SHA)
    # A fixed 3-point grid, so these tests check the runner's logic rather than whatever grid
    # configs/e1_arms.yaml holds today (test_e1_proxy_configs.py pins the real one).
    real_load_plan = module.load_plan
    monkeypatch.setattr(
        module,
        "load_plan",
        lambda *a, **k: dataclasses.replace(real_load_plan(*a, **k), lr_grid=TEST_GRID),
    )
    yield module


def _sweep(module: ModuleType, tmp_path: Path, scale: str = "s", **kwargs: Any) -> Any:
    return module.Sweep(module.SCALE_CONFIGS[scale], tmp_path, **kwargs)


def _write_result(
    sweep: Any,
    run: Any,
    val_loss: float = 3.0,
    *,
    dirty: bool = False,
    train_changes: dict[str, int] | None = None,
) -> Path:
    """A valid result file for ``run``; ``train_changes`` edit the recorded ``train`` config."""
    config = sweep.expected_config(run)
    config["train"].update(train_changes or {})
    result = {
        "schema_version": 2,
        "experiment": sweep.experiment,
        "run": run.name,
        "seed": run.seed,
        "git_commit": "c0ffee",
        "git_dirty": dirty,
        "config": config,
        "started_at": "2026-12-25T10:00:00+00:00",
        "finished_at": "2026-12-25T11:00:00+00:00",
        "device": "mps",
        "torch_version": "0",
        "numpy_version": "0",
        "data_meta_sha256": DATA_SHA,
        "resumes": [],
        "metrics": {
            "final_train_loss": val_loss,
            "final_train_loss_avg": val_loss,
            "final_val_loss": val_loss,
            "train_tokens_per_s": 1.0,
            "tokens_seen": 1,
            "num_params": 1,
            "num_embedding_params": 1,
            "num_non_embedding_params": 0,
            "device_name": None,
            "softmax_impls": [],
            "history": [
                {
                    "step": 1,
                    "train_loss": val_loss,
                    "train_loss_avg": val_loss,
                    "val_loss": val_loss,
                    "lr": run.lr,
                    "train_seconds": 1.0,
                }
            ],
        },
    }
    validate_run_result(result)
    path: Path = sweep.result_file(run)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result), encoding="utf-8")
    return path


def _lr_results(module: ModuleType, sweep: Any, losses: dict[str, list[float]]) -> None:
    """Write LR-phase results: ``losses[family]`` in grid order."""
    plan = module.load_plan()
    for family, values in losses.items():
        rep = plan.arm(plan.lr_representative[family])
        for lr, loss in zip(plan.lr_grid, values, strict=True):
            _write_result(sweep, module.Run(rep, lr, 0), loss)


ALL_FAMILIES = {
    "softmax": [3.2, 3.0, 3.1],
    "window": [3.4, 3.3, 3.2],
    "latent": [3.0, 3.1, 3.2],
    "sparse": [3.3, 3.3, 3.5],
    "recurrent": [3.5, 3.4, 3.6],
}


def test_format_lr(run_sweep: ModuleType) -> None:
    lrs = [1e-3, 2e-3, 4e-3, 2e-3 * 256 / 384, 1.25e-4]
    assert [run_sweep.format_lr(lr) for lr in lrs] == [
        "1e-3",
        "2e-3",
        "4e-3",
        "1.333e-3",
        "1.25e-4",
    ]


def test_substitute_fills_templates_from_the_scale(run_sweep: ModuleType, tmp_path: Path) -> None:
    plan = run_sweep.load_plan()
    for scale, heads, hidden in (("s", 2, 768), ("m", 3, 1152)):
        sweep = _sweep(run_sweep, tmp_path, scale)
        model = sweep.base().model
        assert run_sweep.substitute(plan.arm("gqa").overrides, model) == [
            "model.mixer=gqa",
            f"model.n_kv_heads={heads}",
        ]
        assert run_sweep.substitute(plan.arm("mha_param_matched").overrides, model) == [
            f"model.ffn_hidden={hidden}"
        ]
    assert run_sweep.half_heads(1) == 1
    with pytest.raises(ValueError, match="unknown template"):
        run_sweep.substitute(["model.n_kv_heads={halfheads}"], model)


def test_command_names_the_run_and_resumes(run_sweep: ModuleType) -> None:
    plan = run_sweep.load_plan()
    sweep = run_sweep.Sweep(run_sweep.SCALE_CONFIGS["s"])
    command = sweep.command(run_sweep.Run(plan.arm("gqa"), 2e-3, 1))
    assert command == [
        sys.executable,
        "-m",
        "attnlab.train",
        "--config",
        "configs/e1_proxy_s.yaml",
        "--set",
        "model.mixer=gqa",
        "model.n_kv_heads=2",
        "optim.lr=0.002",
        "seed=1",
        "run=gqa_lr2e-3_seed1",
        "--resume",
        "latest",
    ]
    config = sweep.expected_config(run_sweep.Run(plan.arm("gqa"), 2e-3, 1))
    assert (config["run"], config["seed"], config["optim"]["lr"]) == ("gqa_lr2e-3_seed1", 1, 2e-3)


def test_lr_phase_is_each_representative_times_the_grid(run_sweep: ModuleType) -> None:
    plan = run_sweep.load_plan()
    runs = run_sweep.lr_runs(plan)
    assert len(runs) == len({r.name for r in runs}) == 15
    assert runs[0].name == "mha_lr1e-3_seed0"
    assert {r.seed for r in runs} == {0}
    narrowed = run_sweep.lr_runs(plan, ["gated_deltanet", "mha"])
    assert [r.name for r in narrowed] == [
        f"{arm}_lr{lr}_seed0"
        for arm in ("mha", "gated_deltanet")
        for lr in ("1e-3", "2e-3", "4e-3")
    ]
    with pytest.raises(ValueError, match="not an LR representative"):
        run_sweep.lr_runs(plan, ["gqa"])


def test_select_arms(run_sweep: ModuleType) -> None:
    plan = run_sweep.load_plan()
    assert len(run_sweep.select_arms(plan, "s", None)) == 28
    assert [a.name for a in run_sweep.select_arms(plan, "m", None)] == list(plan.proxy_m_arms)
    assert [a.name for a in run_sweep.select_arms(plan, "s", ["kda", "mha"])] == ["mha", "kda"]
    with pytest.raises(ValueError, match="not one of the Proxy-M arms"):
        run_sweep.select_arms(plan, "m", ["kda"])
    with pytest.raises(ValueError, match="unknown arm"):
        run_sweep.select_arms(plan, "s", ["mhaa"])


def test_choose_lr_takes_the_lowest_val_loss(run_sweep: ModuleType, tmp_path: Path) -> None:
    plan, sweep = run_sweep.load_plan(), _sweep(run_sweep, tmp_path)
    _lr_results(run_sweep, sweep, ALL_FAMILIES)
    choice = run_sweep.choose_lr(plan, sweep, list(run_sweep.FAMILIES))
    assert {f: e["lr"] for f, e in choice.items()} == {
        "softmax": 2e-3,
        "window": 4e-3,
        "latent": 1e-3,
        "sparse": 1e-3,  # a tie goes to the smaller LR
        "recurrent": 2e-3,
    }
    assert {f: e["at_grid_edge"] for f, e in choice.items()} == {
        "softmax": False,
        "window": True,
        "latent": True,
        "sparse": True,
        "recurrent": False,
    }
    assert choice["softmax"]["val_loss"] == {"1e-3": 3.2, "2e-3": 3.0, "4e-3": 3.1}
    assert choice["softmax"]["representative"] == "mha"


def test_scale_choice_applies_the_width_ratio(run_sweep: ModuleType) -> None:
    choice = {"softmax": {"lr": 2e-3, "at_grid_edge": False}}
    scaled = run_sweep.scale_choice(choice, 256 / 384)
    assert scaled["softmax"]["lr"] == pytest.approx(2e-3 * 2 / 3)
    assert scaled["softmax"]["proxy_s_lr"] == 2e-3
    assert choice["softmax"]["lr"] == 2e-3


def test_seed_runs_follow_each_scale_and_arm_with_slow_arms_last(run_sweep: ModuleType) -> None:
    plan = run_sweep.load_plan()
    choice = {f: {"lr": 2e-3} for f in run_sweep.FAMILIES}
    runs = run_sweep.seed_runs(plan, "s", list(plan.arms), choice)
    # 27 arms x 2 seeds, a third seed for 10 of them, kda x 1
    assert len(runs) == len({r.name for r in runs}) == 65
    # a whole seed 0 comes first, then seed 1, then the third seeds
    assert [r.seed for r in runs[:61]] == [0] * 26 + [1] * 26 + [2] * 9
    assert [(r.arm.name, r.seed) for r in runs[-4:]] == [
        ("mha_shaw", 0),
        ("mha_shaw", 1),
        ("mha_shaw", 2),
        ("kda", 0),
    ]
    assert "mha_lr2e-3_seed0" in {r.name for r in run_sweep.lr_runs(plan)} & {r.name for r in runs}

    middle = run_sweep.seed_runs(plan, "m", run_sweep.select_arms(plan, "m", None), choice)
    assert [(r.arm.name, r.seed) for r in middle] == [(name, 0) for name in plan.proxy_m_arms]
    kda = run_sweep.seed_runs(plan, "m", [plan.arm("kda")], choice)
    assert [r.seed for r in kda] == [0]  # the arm's own list holds at every scale


def _arms_file(tmp_path: Path, **seeds: Any) -> Path:
    """The real arms file, with ``seeds`` set to the given value on each named arm."""
    raw = yaml.safe_load((ROOT / "configs" / "e1_arms.yaml").read_text(encoding="utf-8"))
    for arm in raw["arms"]:
        arm.pop("seeds", None)
        if arm["name"] in seeds:
            arm["seeds"] = seeds[arm["name"]]
    path = tmp_path / "arms.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def test_an_arms_seed_mapping_applies_only_at_the_scales_it_names(
    run_sweep: ModuleType, tmp_path: Path
) -> None:
    path = _arms_file(
        tmp_path, mha={"s": [0, 1, 2]}, gqa={"s": [0, 1, 2], "m": [0, 1]}, mqa={"m": [3]}, kda=[0]
    )
    plan = run_sweep.load_plan(path)
    seeds = {
        name: (plan.arm_seeds(plan.arm(name), "s"), plan.arm_seeds(plan.arm(name), "m"))
        for name in ("mha", "gqa", "mqa", "kda", "diff")
    }
    assert seeds == {
        "mha": ((0, 1, 2), (0,)),  # m falls back to the scale's list
        "gqa": ((0, 1, 2), (0, 1)),
        "mqa": ((0, 1), (3,)),  # s falls back to the scale's list
        "kda": ((0,), (0,)),  # a list holds at every scale
        "diff": ((0, 1), (0,)),  # no seeds of its own
    }


@pytest.mark.parametrize(
    ("seeds", "message"),
    [
        ({"s": [0, 1], "l": [0]}, "keys from"),
        ({}, "keys from"),
        ({"s": []}, r"seeds\.s: a seed list must be a non-empty list of distinct seeds"),
        ({"s": [0, 2, 2]}, "distinct seeds"),
        ({"m": 2}, r"seeds\.m: a seed list"),
        ([], "non-empty list"),
        ([1, 1], "distinct seeds"),
    ],
)
def test_bad_arm_seeds_are_refused(
    run_sweep: ModuleType, tmp_path: Path, seeds: Any, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        run_sweep.load_plan(_arms_file(tmp_path, mha=seeds))


def test_missing_representative_runs_are_named(run_sweep: ModuleType, tmp_path: Path) -> None:
    plan, sweep = run_sweep.load_plan(), _sweep(run_sweep, tmp_path)
    _lr_results(run_sweep, sweep, {"softmax": [3.0, 3.1, 3.2]})
    sweep.result_file(run_sweep.Run(plan.arm("mha"), 2e-3, 0)).unlink()
    with pytest.raises(ValueError) as raised:
        run_sweep.choose_lr(plan, sweep, ["softmax", "latent"])
    message = str(raised.value)
    assert "mha_lr2e-3_seed0: missing" in message
    assert all(f"mla_lr{lr}_seed0: missing" in message for lr in ("1e-3", "2e-3", "4e-3"))
    assert "dsa" not in message  # not needed


def test_an_unneeded_incomplete_family_is_left_out(run_sweep: ModuleType, tmp_path: Path) -> None:
    plan, sweep = run_sweep.load_plan(), _sweep(run_sweep, tmp_path)
    _lr_results(run_sweep, sweep, {"softmax": [3.0, 3.1, 3.2]})
    assert list(run_sweep.choose_lr(plan, sweep, ["softmax"])) == ["softmax"]


@pytest.mark.parametrize(
    ("changes", "problem"),
    [({"max_steps": 20}, "train.max_steps"), ({"eval_batches": 1}, "train.eval_batches")],
)
def test_a_stale_result_is_never_chosen_from(
    run_sweep: ModuleType, tmp_path: Path, changes: dict[str, int], problem: str
) -> None:
    plan, sweep = run_sweep.load_plan(), _sweep(run_sweep, tmp_path)
    _lr_results(run_sweep, sweep, {"softmax": [3.0, 3.1, 3.2]})
    _write_result(sweep, run_sweep.Run(plan.arm("mha"), 4e-3, 0), 1.0, train_changes=changes)
    with pytest.raises(ValueError, match=f"stale result: config key '{problem}'"):
        run_sweep.choose_lr(plan, sweep, ["softmax"])


def test_dirty_or_broken_results_are_not_trusted(run_sweep: ModuleType, tmp_path: Path) -> None:
    plan, sweep = run_sweep.load_plan(), _sweep(run_sweep, tmp_path)
    _lr_results(run_sweep, sweep, {"softmax": [3.0, 3.1, 3.2]})
    _write_result(sweep, run_sweep.Run(plan.arm("mha"), 4e-3, 0), dirty=True)
    with pytest.raises(ValueError, match="dirty tree"):
        run_sweep.choose_lr(plan, sweep, ["softmax"])
    assert run_sweep.choose_lr(plan, sweep, ["softmax"], allow_dirty=True)
    sweep.result_file(run_sweep.Run(plan.arm("mha"), 4e-3, 0)).write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="not a valid result file"):
        run_sweep.choose_lr(plan, sweep, ["softmax"])


def _fail(run_sweep: ModuleType, sweep: Any, run: Any, last_line: str) -> Any:
    def launcher(command: list[str], log: Path, lock: int) -> int:
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(f"Traceback (most recent call last):\n{last_line}\n", encoding="utf-8")
        return 1

    return run_sweep.execute(sweep, [run], launcher=launcher)


def test_a_diverged_lr_run_needs_an_explicit_exclusion(
    run_sweep: ModuleType, tmp_path: Path
) -> None:
    plan, sweep = run_sweep.load_plan(), _sweep(run_sweep, tmp_path)
    _lr_results(run_sweep, sweep, {"softmax": [3.0, 3.1, 3.2]})
    run = run_sweep.Run(plan.arm("mha"), 4e-3, 0)
    sweep.result_file(run).unlink()
    summary = _fail(
        run_sweep,
        sweep,
        run,
        "attnlab.train.loop.DivergedError: train loss is nan at step 7: the run diverged\n"
        "UserWarning: something printed on the way out",
    )
    assert summary.failed and summary.failed[0][1].startswith("diverged")
    record = json.loads(sweep.failure_file(run).read_text(encoding="utf-8"))
    assert (record["status"], record["exit_code"], record["git_commit"]) == (
        "diverged",
        1,
        "c0ffee",
    )

    with pytest.raises(ValueError, match="mha_lr4e-3_seed0: diverged"):
        run_sweep.choose_lr(plan, sweep, ["softmax"])
    choice = run_sweep.choose_lr(plan, sweep, ["softmax"], exclude_diverged=True)
    assert (choice["softmax"]["lr"], choice["softmax"]["diverged"]) == (1e-3, ["4e-3"])


def test_a_crashed_lr_run_cannot_be_excluded(run_sweep: ModuleType, tmp_path: Path) -> None:
    plan, sweep = run_sweep.load_plan(), _sweep(run_sweep, tmp_path)
    _lr_results(run_sweep, sweep, {"softmax": [3.0, 3.1, 3.2]})
    run = run_sweep.Run(plan.arm("mha"), 4e-3, 0)
    sweep.result_file(run).unlink()
    _fail(run_sweep, sweep, run, "RuntimeError: MPS backend out of memory")
    with pytest.raises(ValueError, match="mha_lr4e-3_seed0: failed, see"):
        run_sweep.choose_lr(plan, sweep, ["softmax"], exclude_diverged=True)


def test_execute_skips_runs_with_results_and_carries_on_after_a_failure(
    run_sweep: ModuleType, tmp_path: Path
) -> None:
    plan, sweep = run_sweep.load_plan(), _sweep(run_sweep, tmp_path)
    runs = run_sweep.lr_runs(plan, ["mha"])
    _write_result(sweep, runs[0])
    launched: list[str] = []

    def launcher(command: list[str], log: Path, lock: int) -> int:
        run = next(r for r in runs if f"run={r.name}" in command)
        launched.append(run.name)
        log.parent.mkdir(parents=True, exist_ok=True)
        if run is runs[1]:
            log.write_text("RuntimeError: boom\n", encoding="utf-8")
            return 1
        _write_result(sweep, run)
        return 0

    summary = run_sweep.execute(sweep, runs, launcher=launcher)
    assert launched == [runs[1].name, runs[2].name]
    assert summary.skipped == [runs[0].name]
    assert summary.done == [runs[2].name]
    assert [name for name, _ in summary.failed] == [runs[1].name]
    assert str(sweep.log_file(runs[1])) in summary.text()

    # A second invocation retries only the failed run, and clears its failure record.
    def retry(command: list[str], log: Path, lock: int) -> int:
        _write_result(sweep, runs[1])
        return 0

    again = run_sweep.execute(sweep, runs, launcher=retry)
    assert again.done == [runs[1].name]
    assert again.skipped == [runs[0].name, runs[2].name]
    assert not sweep.failure_file(runs[1]).exists()


def _checkpoints(sweep: Any, run: Any, launched_at: str | None = "c0ffee") -> Path:
    """A periodic and a final checkpoint for ``run``, in the trainer's layout but tiny."""
    directory: Path = sweep.checkpoint_dir(run)
    directory.mkdir(parents=True)
    blob = {"model": {"w": torch.ones(4)}, "optimizer": {}, "step": 1, "config": {}}
    for name in ("step_250.pt", "final.pt"):
        torch.save(blob, directory / name)
    if launched_at is not None:
        (directory / "launch.json").write_text(json.dumps({"git_commit": launched_at}))
    return directory


def _checkpoint_names(directory: Path) -> list[str]:
    return sorted(p.name for p in directory.glob("*.pt"))


def _keys(path: Path) -> set[str]:
    return set(torch.load(path, weights_only=True))


def test_a_run_with_its_result_keeps_only_a_slim_final_checkpoint(
    run_sweep: ModuleType, tmp_path: Path
) -> None:
    plan, sweep = run_sweep.load_plan(), _sweep(run_sweep, tmp_path)
    good, bad, earlier = run_sweep.lr_runs(plan, ["mha"])
    for run in (good, bad, earlier):
        _checkpoints(sweep, run)
    _write_result(sweep, earlier)  # finished, but the sweep stopped before tidying it

    def launcher(command: list[str], log: Path, lock: int) -> int:
        if f"run={bad.name}" in command:
            return 1
        _write_result(sweep, good)
        return 0

    run_sweep.execute(sweep, [good, bad, earlier], launcher=launcher)
    for run in (good, earlier):
        assert _checkpoint_names(sweep.checkpoint_dir(run)) == ["final.pt"]
        assert _keys(sweep.checkpoint_dir(run) / "final.pt") == {"model", "step", "config"}
    assert len(_checkpoint_names(sweep.checkpoint_dir(bad))) == 2  # it can still resume
    assert "optimizer" in _keys(sweep.checkpoint_dir(bad) / "final.pt")


def test_a_checkpoint_that_cannot_be_slimmed_is_left_with_a_warning(
    run_sweep: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    plan, sweep = run_sweep.load_plan(), _sweep(run_sweep, tmp_path)
    run = run_sweep.lr_runs(plan, ["mha"])[0]
    final = _checkpoints(sweep, run) / "final.pt"
    final.write_bytes(b"not a checkpoint")
    _write_result(sweep, run)
    summary = run_sweep.execute(sweep, [run], launcher=lambda *a: pytest.fail("launched"))
    assert summary.skipped == [run.name] and not summary.failed
    assert final.read_bytes() == b"not a checkpoint"
    assert "could not slim" in capsys.readouterr().err


def test_a_stale_result_is_reported_and_left_alone(run_sweep: ModuleType, tmp_path: Path) -> None:
    plan, sweep = run_sweep.load_plan(), _sweep(run_sweep, tmp_path)
    run = run_sweep.lr_runs(plan, ["mha"])[0]
    path = _write_result(sweep, run, train_changes={"max_steps": 20})
    before = path.read_text(encoding="utf-8")
    summary = run_sweep.execute(sweep, [run], launcher=lambda *a: pytest.fail("launched"))
    assert not summary.skipped and "stale result" in summary.failed[0][1]
    assert path.read_text(encoding="utf-8") == before


def test_a_tree_that_turns_dirty_stops_the_sweep(
    run_sweep: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan, sweep = run_sweep.load_plan(), _sweep(run_sweep, tmp_path)
    runs = run_sweep.lr_runs(plan, ["mha"])

    def launcher(command: list[str], log: Path, lock: int) -> int:
        _write_result(sweep, runs[0])
        monkeypatch.setattr(run_sweep, "git_info", lambda *a, **k: {"commit": "c", "dirty": True})
        return 0

    summary = run_sweep.execute(sweep, runs, launcher=launcher)
    assert summary.done == [runs[0].name]
    assert summary.not_run == [runs[1].name, runs[2].name]
    assert summary.stopped is not None and "uncommitted changes" in summary.stopped


@pytest.mark.parametrize(
    "git", [{"commit": "c0ffee", "dirty": True}, {"commit": "unknown", "dirty": False}]
)
def test_main_refuses_a_tree_it_cannot_pin(
    run_sweep: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    git: dict[str, Any],
) -> None:
    monkeypatch.setattr(run_sweep, "git_info", lambda *a, **k: dict(git))
    monkeypatch.setattr(run_sweep, "execute", lambda *a, **k: pytest.fail("ran"))
    argv = ["--scale", "s", "--phase", "lr", "--results-root", str(tmp_path)]
    assert run_sweep.main(argv) == 2
    assert "error:" in capsys.readouterr().err


def test_main_refuses_an_lr_sweep_at_proxy_m(
    run_sweep: ModuleType, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as raised:
        run_sweep.main(["--scale", "m", "--phase", "lr"])
    assert raised.value.code == 2
    assert "Proxy-M has no LR sweep" in capsys.readouterr().err


def test_dry_run_prints_and_writes_nothing(
    run_sweep: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(run_sweep, "execute", lambda *a, **k: pytest.fail("ran"))
    sweep = _sweep(run_sweep, tmp_path)
    _lr_results(run_sweep, sweep, ALL_FAMILIES)
    before = sorted(tmp_path.rglob("*"))
    argv = ["--scale", "m", "--phase", "seeds", "--dry-run", "--results-root", str(tmp_path)]
    assert run_sweep.main(argv) == 0
    out = capsys.readouterr().out
    assert "8 planned run(s); nothing was run" in out
    assert (
        "mha_lr1.333e-3_seed0" in out
        and "_seed1" not in out
        and "--config configs/e1_proxy_m.yaml" in out
    )
    assert sorted(tmp_path.rglob("*")) == before


def test_seeds_phase_writes_lr_choice_then_runs(
    run_sweep: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[Any] = []

    def fake_execute(sweep: Any, runs: list[Any], **kwargs: Any) -> Any:
        seen.append((sweep.experiment, [r.name for r in runs]))
        return run_sweep.Summary()

    monkeypatch.setattr(run_sweep, "execute", fake_execute)
    _lr_results(run_sweep, _sweep(run_sweep, tmp_path), ALL_FAMILIES)
    argv = ["--scale", "m", "--phase", "seeds", "--results-root", str(tmp_path)]
    assert run_sweep.main(argv) == 0
    choice = json.loads(
        (tmp_path / "results" / "e1_proxy_m" / "lr_choice.json").read_text(encoding="utf-8")
    )
    assert choice["window"]["proxy_s_lr"] == 4e-3
    assert choice["window"]["lr"] == pytest.approx(4e-3 * 256 / 384)
    assert seen[0][0] == "e1_proxy_m" and len(seen[0][1]) == 8


@pytest.mark.parametrize("flag", [["--max-steps", "20"], ["--allow-dirty"]])
def test_smoke_runs_never_share_names_with_real_ones(
    run_sweep: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str], flag: list[str]
) -> None:
    argv = ["--scale", "s", "--phase", "lr", "--dry-run", "--results-root", str(tmp_path)]
    assert run_sweep.main([*argv, *flag]) == 0
    out = capsys.readouterr().out
    assert out.count("experiment=e1_proxy_s_smoke") == 15


# --- restarts --------------------------------------------------------------------------------


def _never(*args: Any) -> int:
    pytest.fail("launched")


DIVERGED = "attnlab.train.loop.DivergedError: train loss is nan at step 7: the run diverged"


def test_a_diverged_run_is_not_launched_again_until_its_record_is_deleted(
    run_sweep: ModuleType, tmp_path: Path
) -> None:
    plan, sweep = run_sweep.load_plan(), _sweep(run_sweep, tmp_path)
    run = run_sweep.Run(plan.arm("mha"), 4e-3, 0)
    _fail(run_sweep, sweep, run, DIVERGED)
    before = sweep.failure_file(run).read_text(encoding="utf-8")

    summary = run_sweep.execute(sweep, [run], launcher=_never)
    ((name, why),) = summary.failed
    assert name == run.name and why.startswith("diverged on an earlier launch")
    assert f"delete {sweep.failure_file(run)} to retry" in why and "outdated" not in why
    assert sweep.failure_file(run).read_text(encoding="utf-8") == before

    sweep.failure_file(run).unlink()
    launched: list[str] = []

    def launcher(command: list[str], log: Path, lock: int) -> int:
        launched.append(run.name)
        _write_result(sweep, run)
        return 0

    assert run_sweep.execute(sweep, [run], launcher=launcher).done == [run.name]
    assert launched == [run.name]


def test_an_interrupted_run_resumes_only_at_the_commit_that_started_it(
    run_sweep: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan, sweep = run_sweep.load_plan(), _sweep(run_sweep, tmp_path)
    run = run_sweep.lr_runs(plan, ["mha"])[0]
    directory = sweep.checkpoint_dir(run)

    def interrupted(command: list[str], log: Path, lock: int) -> int:
        (directory / "step_250.pt").write_bytes(b"x")
        return -9

    run_sweep.execute(sweep, [run], launcher=interrupted)
    assert json.loads((directory / "launch.json").read_text()) == {"git_commit": "c0ffee"}
    seen: list[str] = []

    def record(command: list[str], log: Path, lock: int) -> int:
        seen.append("launched")
        return 1

    run_sweep.execute(sweep, [run], launcher=record)  # same commit: resumed
    assert seen == ["launched"]

    monkeypatch.setattr(run_sweep, "git_info", lambda *a, **k: {"commit": "beef", "dirty": False})
    ((_, why),) = run_sweep.execute(sweep, [run], launcher=_never).failed
    assert "started at commit c0ffee and HEAD is beef" in why
    assert f"delete {directory} to restart from scratch" in why
    assert json.loads((directory / "launch.json").read_text()) == {"git_commit": "c0ffee"}


def test_checkpoints_of_unknown_origin_are_not_resumed(
    run_sweep: ModuleType, tmp_path: Path
) -> None:
    plan, sweep = run_sweep.load_plan(), _sweep(run_sweep, tmp_path)
    run = run_sweep.lr_runs(plan, ["mha"])[0]
    _checkpoints(sweep, run, launched_at=None)
    ((_, why),) = run_sweep.execute(sweep, [run], launcher=_never).failed
    assert "unknown commit" in why


def test_a_run_that_left_no_checkpoint_starts_afresh_at_a_new_commit(
    run_sweep: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan, sweep = run_sweep.load_plan(), _sweep(run_sweep, tmp_path)
    run = run_sweep.lr_runs(plan, ["mha"])[0]
    _fail(run_sweep, sweep, run, "RuntimeError: a bug")
    monkeypatch.setattr(run_sweep, "git_info", lambda *a, **k: {"commit": "beef", "dirty": False})
    _fail(run_sweep, sweep, run, "RuntimeError: a bug")
    launch_json = sweep.checkpoint_dir(run) / "launch.json"
    assert json.loads(launch_json.read_text()) == {"git_commit": "beef"}


# --- what an existing result is checked against ----------------------------------------------


def test_a_result_from_other_data_is_not_skipped_or_chosen(
    run_sweep: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan, sweep = run_sweep.load_plan(), _sweep(run_sweep, tmp_path)
    _lr_results(run_sweep, sweep, {"softmax": [3.0, 3.1, 3.2]})
    run = run_sweep.Run(plan.arm("mha"), 1e-3, 0)
    monkeypatch.setattr(run_sweep, "data_sha256", lambda planned: "e" * 64)
    summary = run_sweep.execute(sweep, [run], launcher=_never)
    assert not summary.skipped and "trained on other data" in summary.failed[0][1]
    with pytest.raises(ValueError, match="trained on other data"):
        run_sweep.choose_lr(plan, sweep, ["softmax"])

    def unreadable(planned: dict[str, Any]) -> str:
        raise FileNotFoundError("meta.json")

    monkeypatch.setattr(run_sweep, "data_sha256", unreadable)
    assert "cannot read the data" in run_sweep.execute(sweep, [run], launcher=_never).failed[0][1]


def test_data_sha256_hashes_the_meta_file_of_the_planned_data(run_sweep: ModuleType) -> None:
    fixture = ROOT / "tests" / "fixtures" / "tiny_corpus"
    planned = {"data": {"data_dir": "tests/fixtures/tiny_corpus"}}  # relative to the repository
    expected = hashlib.sha256((fixture / "meta.json").read_bytes()).hexdigest()
    assert run_sweep.real_data_sha256(planned) == expected
    assert run_sweep.real_data_sha256({"data": {"data_dir": None}}) is None


def test_a_result_from_another_commit_is_used_with_a_warning(
    run_sweep: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    plan, sweep = run_sweep.load_plan(), _sweep(run_sweep, tmp_path)
    run = run_sweep.lr_runs(plan, ["mha"])[0]
    _write_result(sweep, run)
    assert run_sweep.execute(sweep, [run], launcher=_never).skipped == [run.name]
    assert "warning" not in capsys.readouterr().err
    monkeypatch.setattr(run_sweep, "git_info", lambda *a, **k: {"commit": "beef", "dirty": False})
    assert run_sweep.execute(sweep, [run], launcher=_never).skipped == [run.name]
    assert "made at commit c0ffee, HEAD is beef" in capsys.readouterr().err


@pytest.mark.parametrize("outdated", ["commit", "config", "no config"])
def test_an_outdated_diverged_record_is_reported_and_not_used(
    run_sweep: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outdated: str
) -> None:
    plan, sweep = run_sweep.load_plan(), _sweep(run_sweep, tmp_path)
    _lr_results(run_sweep, sweep, {"softmax": [3.0, 3.1, 3.2]})
    run = run_sweep.Run(plan.arm("mha"), 4e-3, 0)
    sweep.result_file(run).unlink()
    _fail(run_sweep, sweep, run, DIVERGED)
    assert run_sweep.choose_lr(plan, sweep, ["softmax"], exclude_diverged=True)

    record = json.loads(sweep.failure_file(run).read_text(encoding="utf-8"))
    if outdated == "commit":
        record["git_commit"], why = "beef", "made at commit beef, HEAD is c0ffee"
    elif outdated == "config":
        record["config"]["train"]["eval_batches"], why = 1, "'train.eval_batches' differs"
    else:
        del record["config"]
        why = "holds no config"
    sweep.failure_file(run).write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="diverged record is outdated") as raised:
        run_sweep.choose_lr(plan, sweep, ["softmax"], exclude_diverged=True)
    assert why in str(raised.value)
    ((_, message),) = run_sweep.execute(sweep, [run], launcher=_never).failed
    assert "The record is outdated" in message  # still not launched by itself


def test_a_fresh_result_that_fails_validation_keeps_its_checkpoints(
    run_sweep: ModuleType, tmp_path: Path
) -> None:
    plan, sweep = run_sweep.load_plan(), _sweep(run_sweep, tmp_path)
    run = run_sweep.lr_runs(plan, ["mha"])[0]

    def launcher(command: list[str], log: Path, lock: int) -> int:
        for name in ("step_250.pt", "final.pt"):
            torch.save(
                {"model": {}, "optimizer": {}, "step": 1, "config": {}},
                sweep.checkpoint_dir(run) / name,
            )
        _write_result(sweep, run, dirty=True)
        return 0

    summary = run_sweep.execute(sweep, [run], launcher=launcher)
    assert not summary.done
    assert "dirty tree" in summary.failed[0][1] and "checkpoints kept" in summary.failed[0][1]
    directory = sweep.checkpoint_dir(run)
    assert _checkpoint_names(directory) == ["final.pt", "step_250.pt"]
    assert "optimizer" in _keys(directory / "final.pt")


def test_a_stale_result_says_what_to_delete(run_sweep: ModuleType, tmp_path: Path) -> None:
    plan, sweep = run_sweep.load_plan(), _sweep(run_sweep, tmp_path)
    run = run_sweep.lr_runs(plan, ["mha"])[0]
    path = _write_result(sweep, run, train_changes={"max_steps": 20})
    hint = f"delete {path} and {sweep.checkpoint_dir(run)}"
    assert hint in run_sweep.execute(sweep, [run], launcher=_never).failed[0][1]
    with pytest.raises(ValueError) as raised:
        run_sweep.choose_lr(plan, sweep, ["softmax"])
    assert hint in str(raised.value)


# --- the lock --------------------------------------------------------------------------------


def _is_locked(directory: Path) -> bool:
    handle = os.open(directory / "run.lock", os.O_RDWR)
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(handle)
    return False


def test_a_locked_run_is_left_to_its_holder(run_sweep: ModuleType, tmp_path: Path) -> None:
    plan, sweep = run_sweep.load_plan(), _sweep(run_sweep, tmp_path)
    held, free = run_sweep.lr_runs(plan, ["mha"])[:2]

    def launcher(command: list[str], log: Path, lock: int) -> int:
        assert _is_locked(sweep.checkpoint_dir(free))  # locked while it trains
        _write_result(sweep, free)
        return 0

    with run_sweep.run_lock(sweep.checkpoint_dir(held)):
        summary = run_sweep.execute(sweep, [held, free], launcher=launcher)
    assert summary.done == [free.name]  # the sweep carries on
    ((name, why),) = summary.failed
    assert name == held.name and f"runner PID {os.getpid()}" in why
    assert not _is_locked(sweep.checkpoint_dir(held))
    assert not _is_locked(sweep.checkpoint_dir(free))  # a leftover lock file holds nothing


def test_an_orphaned_training_process_keeps_the_run_locked(
    run_sweep: ModuleType, tmp_path: Path
) -> None:
    directory, release = tmp_path / "ckpt", tmp_path / "release"
    started = tmp_path / "started"
    child = (
        "import pathlib, sys, time\n"
        "pathlib.Path(sys.argv[1]).touch()\n"
        "while not pathlib.Path(sys.argv[2]).exists(): time.sleep(0.01)\n"
    )
    command = [sys.executable, "-c", child, str(started), str(release)]
    with run_sweep.run_lock(directory) as lock:
        inherited = os.dup(lock)
        thread = threading.Thread(
            target=run_sweep.launch, args=(command, tmp_path / "log", inherited)
        )
        thread.start()
        deadline = time.monotonic() + 30
        while not started.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert started.exists()
        os.close(inherited)
    # The runner's descriptors are closed, as if it had died; the child still holds the lock.
    try:
        assert _is_locked(directory)
    finally:
        release.touch()
        thread.join(timeout=30)
    assert not _is_locked(directory)
