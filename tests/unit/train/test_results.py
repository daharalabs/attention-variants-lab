"""Tests for the run-result JSON: writing, validation and git provenance."""

from __future__ import annotations

import copy
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from attnlab.models.config import ModelConfig
from attnlab.train.config import DataConfig, OptimConfig, RunConfig, TrainConfig
from attnlab.train.results import (
    SCHEMA_VERSION,
    git_info,
    result_path,
    validate_run_result,
    write_run_result,
)

pytestmark = pytest.mark.unit


def _cfg(tmp_path: Path) -> RunConfig:
    return RunConfig(
        experiment="exp",
        run="r0",
        seed=5,
        model=ModelConfig(vocab_size=64, d_model=32, n_layers=1, n_heads=4),
        data=DataConfig(data_dir="data", seq_len=16, batch_size=2),
        optim=OptimConfig(),
        train=TrainConfig(max_steps=10, eval_every=5, eval_batches=2),
        results_dir=str(tmp_path / "results"),
    )


def _metrics() -> dict[str, Any]:
    return {
        "final_train_loss": 2.5,
        "final_val_loss": 2.75,
        "final_train_loss_avg": 2.625,
        "tokens_seen": 320,
        "train_tokens_per_s": 1234.5,
        "num_params": 10_000,
        "num_embedding_params": 2_000,
        "num_non_embedding_params": 8_000,
        "peak_memory_bytes": None,
        "softmax_impls": ["reference"],
        "device_name": None,
        "history": [
            {
                "step": 0,
                "train_loss": 4.0,
                "train_loss_avg": 4.0,
                "val_loss": None,
                "lr": 1e-4,
                "train_seconds": None,
            },
            {
                "step": 10,
                "train_loss": 2.5,
                "train_loss_avg": 2.625,
                "val_loss": 2.75,
                "lr": 1e-5,
                "train_seconds": 12.5,
            },
        ],
    }


def _written(tmp_path: Path) -> tuple[Path, dict[str, Any]]:
    path = write_run_result(
        _cfg(tmp_path),
        _metrics(),
        started_at="2026-12-19T10:00:00+00:00",
        finished_at="2026-12-19T10:01:00+00:00",
        device="cpu",
        checkpoint="checkpoints/exp/r0/final.pt",
        data_meta_sha256=None,
    )
    return path, json.loads(path.read_text(encoding="utf-8"))


def test_validate_accepts_written_result(tmp_path: Path) -> None:
    path, obj = _written(tmp_path)
    assert path == tmp_path / "results" / "exp" / "r0.json"
    validate_run_result(obj)
    assert obj["schema_version"] == SCHEMA_VERSION
    assert obj["seed"] == 5
    assert obj["config"]["model"]["d_model"] == 32
    assert obj["checkpoint"] == "checkpoints/exp/r0/final.pt"
    assert isinstance(obj["git_commit"], str)
    assert isinstance(obj["git_dirty"], bool)
    assert obj["metrics"]["history"][0]["train_loss"] == 4.0


@pytest.mark.parametrize(
    "where",
    [
        ("numpy_version",),
        ("data_meta_sha256",),
        ("metrics", "num_embedding_params"),
        ("metrics", "num_non_embedding_params"),
    ],
)
def test_validate_requires_schema_v2_fields(tmp_path: Path, where: tuple[str, ...]) -> None:
    _, obj = _written(tmp_path)
    target = obj["metrics"] if where[0] == "metrics" else obj
    del target[where[-1]]
    with pytest.raises(ValueError, match=where[-1]):
        validate_run_result(obj)


def test_validate_requires_softmax_impls(tmp_path: Path) -> None:
    _, obj = _written(tmp_path)
    assert obj["metrics"]["softmax_impls"] == ["reference"]
    del obj["metrics"]["softmax_impls"]
    with pytest.raises(ValueError, match="softmax_impls"):
        validate_run_result(obj)
    obj["metrics"]["softmax_impls"] = "reference"  # a string, not a list
    with pytest.raises(ValueError, match="softmax_impls"):
        validate_run_result(obj)
    obj["metrics"]["softmax_impls"] = [1]
    with pytest.raises(ValueError, match="softmax_impls"):
        validate_run_result(obj)
    obj["metrics"]["softmax_impls"] = []  # no mixer has the switch: allowed
    validate_run_result(obj)


def test_validate_requires_train_loss_avg(tmp_path: Path) -> None:
    _, obj = _written(tmp_path)
    del obj["metrics"]["final_train_loss_avg"]
    with pytest.raises(ValueError, match="final_train_loss_avg"):
        validate_run_result(obj)
    _, obj = _written(tmp_path / "again")
    del obj["metrics"]["history"][1]["train_loss_avg"]
    with pytest.raises(ValueError, match=r"history\[1\]\.train_loss_avg"):
        validate_run_result(obj)
    obj["metrics"]["history"][1]["train_loss_avg"] = "low"
    with pytest.raises(ValueError, match=r"history\[1\]\.train_loss_avg"):
        validate_run_result(obj)


def test_validate_requires_device_name_and_train_seconds_but_allows_null(tmp_path: Path) -> None:
    _, obj = _written(tmp_path)
    assert obj["metrics"]["device_name"] is None
    assert obj["metrics"]["history"][0]["train_seconds"] is None
    obj["metrics"]["device_name"] = "NVIDIA H100 80GB HBM3"
    validate_run_result(obj)
    obj["metrics"]["device_name"] = 3
    with pytest.raises(ValueError, match="device_name"):
        validate_run_result(obj)
    del obj["metrics"]["device_name"]
    with pytest.raises(ValueError, match="device_name"):
        validate_run_result(obj)

    _, obj = _written(tmp_path / "again")
    obj["metrics"]["history"][1]["train_seconds"] = "slow"
    with pytest.raises(ValueError, match=r"history\[1\]\.train_seconds"):
        validate_run_result(obj)
    del obj["metrics"]["history"][1]["train_seconds"]
    with pytest.raises(ValueError, match=r"history\[1\]\.train_seconds"):
        validate_run_result(obj)


def _resume(step: int = 6) -> dict[str, Any]:
    return {
        "step": step,
        "checkpoint": f"ckpt/step_{step}.pt",
        "git_commit": "c0ffee",
        "git_dirty": False,
        "data_meta_sha256": None,
    }


def test_validate_requires_resumes(tmp_path: Path) -> None:
    _, obj = _written(tmp_path)
    assert obj["resumes"] == []  # an uninterrupted run
    del obj["resumes"]
    with pytest.raises(ValueError, match="resumes"):
        validate_run_result(obj)
    obj["resumes"] = "none"
    with pytest.raises(ValueError, match="resumes"):
        validate_run_result(obj)
    obj["resumes"] = [_resume()]
    validate_run_result(obj)
    obj["resumes"] = [{**_resume(), "step": "6"}]
    with pytest.raises(ValueError, match=r"resumes\[0\]\.step"):
        validate_run_result(obj)
    obj["resumes"] = [{"step": 6}]
    with pytest.raises(ValueError, match=r"resumes\[0\]\.checkpoint"):
        validate_run_result(obj)


@pytest.mark.parametrize("key", ["git_commit", "git_dirty", "data_meta_sha256"])
def test_each_resume_records_its_session_provenance(tmp_path: Path, key: str) -> None:
    _, obj = _written(tmp_path)
    obj["resumes"] = [_resume()]
    validate_run_result(obj)
    del obj["resumes"][0][key]
    with pytest.raises(ValueError, match=rf"resumes\[0\]\.{key}"):
        validate_run_result(obj)
    obj["resumes"][0][key] = 5
    with pytest.raises(ValueError, match=rf"resumes\[0\]\.{key}"):
        validate_run_result(obj)


def test_written_resumes_are_recorded(tmp_path: Path) -> None:
    resumes = [_resume(4), _resume(8)]
    path = write_run_result(
        _cfg(tmp_path),
        _metrics(),
        started_at="2026-12-19T10:00:00+00:00",
        finished_at="2026-12-19T10:01:00+00:00",
        device="cpu",
        data_meta_sha256=None,
        resumes=resumes,
    )
    assert json.loads(path.read_text(encoding="utf-8"))["resumes"] == resumes


def test_schema_version_is_2(tmp_path: Path) -> None:
    _, obj = _written(tmp_path)
    assert SCHEMA_VERSION == 2
    assert obj["schema_version"] == 2


def test_data_meta_sha256_may_be_null(tmp_path: Path) -> None:
    _, obj = _written(tmp_path)
    assert obj["data_meta_sha256"] is None
    validate_run_result(obj)
    obj["data_meta_sha256"] = "ab" * 32
    validate_run_result(obj)
    obj["data_meta_sha256"] = 7
    with pytest.raises(ValueError, match="data_meta_sha256"):
        validate_run_result(obj)


def test_remote_paths_flag_is_optional_and_only_true(tmp_path: Path) -> None:
    _, obj = _written(tmp_path)
    validate_run_result(obj)
    obj["remote_paths"] = True
    validate_run_result(obj)
    obj["remote_paths"] = False
    with pytest.raises(ValueError, match="remote_paths"):
        validate_run_result(obj)


def test_checkpoint_key_is_optional(tmp_path: Path) -> None:
    _, obj = _written(tmp_path)
    del obj["checkpoint"]
    validate_run_result(obj)


def test_validate_rejects_missing_commit(tmp_path: Path) -> None:
    _, obj = _written(tmp_path)
    del obj["git_commit"]
    with pytest.raises(ValueError, match="git_commit"):
        validate_run_result(obj)


def test_validate_rejects_wrong_type(tmp_path: Path) -> None:
    _, obj = _written(tmp_path)
    obj["seed"] = "0"
    with pytest.raises(ValueError, match="seed"):
        validate_run_result(obj)
    obj["seed"] = True  # a bool is not an int here
    with pytest.raises(ValueError, match="seed"):
        validate_run_result(obj)


@pytest.mark.parametrize("bad", ["missing", "empty"])
def test_validate_requires_history(tmp_path: Path, bad: str) -> None:
    _, obj = _written(tmp_path)
    if bad == "missing":
        del obj["metrics"]["history"]
    else:
        obj["metrics"]["history"] = []
    with pytest.raises(ValueError, match="history"):
        validate_run_result(obj)


def test_validate_names_a_bad_history_entry(tmp_path: Path) -> None:
    _, obj = _written(tmp_path)
    obj["metrics"]["history"][1]["lr"] = "high"
    with pytest.raises(ValueError, match=r"history\[1\].lr"):
        validate_run_result(obj)


def test_validate_rejects_bad_timestamp_and_metric_type(tmp_path: Path) -> None:
    _, obj = _written(tmp_path)
    bad_time = copy.deepcopy(obj)
    bad_time["started_at"] = "yesterday"
    with pytest.raises(ValueError, match="started_at"):
        validate_run_result(bad_time)
    bad_metric = copy.deepcopy(obj)
    bad_metric["metrics"]["tokens_seen"] = 1.5
    with pytest.raises(ValueError, match="tokens_seen"):
        validate_run_result(bad_metric)


def test_peak_memory_is_optional_but_typed(tmp_path: Path) -> None:
    _, obj = _written(tmp_path)
    del obj["metrics"]["peak_memory_bytes"]
    validate_run_result(obj)
    obj["metrics"]["peak_memory_bytes"] = 1024
    validate_run_result(obj)
    obj["metrics"]["peak_memory_bytes"] = "lots"
    with pytest.raises(ValueError, match="peak_memory_bytes"):
        validate_run_result(obj)


def test_write_refuses_an_invalid_result_and_writes_nothing(tmp_path: Path) -> None:
    metrics = _metrics()
    metrics["history"] = []
    with pytest.raises(ValueError, match="history"):
        write_run_result(
            _cfg(tmp_path),
            metrics,
            started_at="2026-12-19T10:00:00+00:00",
            finished_at="2026-12-19T10:01:00+00:00",
            device="cpu",
            data_meta_sha256=None,
        )
    assert not (tmp_path / "results").exists()


def test_git_info_outside_a_repo(tmp_path: Path) -> None:
    assert git_info(tmp_path) == {"commit": "unknown", "dirty": False}


def test_git_info_reports_commit_and_dirty_flag(tmp_path: Path) -> None:
    def git(*args: str) -> str:
        done = subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
            cwd=tmp_path,
            check=True,
            capture_output=True,
            text=True,
        )
        return done.stdout.strip()

    git("init", "-q")
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    git("add", "a.txt")
    git("commit", "-q", "-m", "first")
    info = git_info(tmp_path)
    assert info == {"commit": git("rev-parse", "HEAD"), "dirty": False}
    (tmp_path / "a.txt").write_text("changed", encoding="utf-8")
    assert git_info(tmp_path)["dirty"] is True


def _repo(tmp_path: Path) -> Path:
    def git(*args: str) -> None:
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )

    git("init", "-q")
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    git("add", "a.txt")
    git("commit", "-q", "-m", "first")
    return tmp_path


def test_untracked_outputs_do_not_make_the_run_dirty(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    (repo / "results" / "exp").mkdir(parents=True)
    (repo / "results" / "exp" / "run0.json").write_text("{}", encoding="utf-8")
    (repo / "checkpoints").mkdir()
    (repo / "checkpoints" / "final.pt").write_bytes(b"\0")
    (repo / ".coverage").write_text("", encoding="utf-8")
    assert git_info(repo)["dirty"] is False


def test_modified_tracked_file_or_new_source_file_makes_the_run_dirty(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    (repo / "a.txt").write_text("changed", encoding="utf-8")
    assert git_info(repo)["dirty"] is True
    (repo / "a.txt").write_text("a", encoding="utf-8")
    assert git_info(repo)["dirty"] is False
    (repo / "src").mkdir()
    (repo / "src" / "new_mixer.py").write_text("x = 1\n", encoding="utf-8")
    assert git_info(repo)["dirty"] is True


def test_modified_tracked_outputs_do_not_make_the_run_dirty(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    for name in ("results", "logs", "src"):
        (repo / name).mkdir()
        (repo / name / "x.json").write_text("1", encoding="utf-8")
    for args in (["add", "-A"], ["commit", "-q", "-m", "outputs"]):
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
            cwd=repo,
            check=True,
            capture_output=True,
        )
    (repo / "results" / "x.json").write_text("2", encoding="utf-8")
    (repo / "logs" / "x.json").write_text("2", encoding="utf-8")
    assert git_info(repo)["dirty"] is False
    assert git_info(repo / "src")["dirty"] is False  # the rule is the same from a subdirectory
    (repo / "src" / "x.json").write_text("2", encoding="utf-8")
    assert git_info(repo / "results")["dirty"] is True


def test_write_uses_the_git_info_it_is_given(tmp_path: Path) -> None:
    path = write_run_result(
        _cfg(tmp_path),
        _metrics(),
        started_at="2026-12-19T10:00:00+00:00",
        finished_at="2026-12-19T10:01:00+00:00",
        device="cpu",
        data_meta_sha256=None,
        git={"commit": "abc123", "dirty": True},
    )
    obj = json.loads(path.read_text(encoding="utf-8"))
    assert (obj["git_commit"], obj["git_dirty"]) == ("abc123", True)


def test_result_path_is_results_dir_experiment_run(tmp_path: Path) -> None:
    assert result_path(_cfg(tmp_path)) == tmp_path / "results" / "exp" / "r0.json"


def test_mqar_accuracy_is_optional_but_typed(tmp_path: Path) -> None:
    _, obj = _written(tmp_path)
    validate_run_result(obj)  # absent: a text run has no recall score
    obj["metrics"]["mqar_accuracy"] = 0.75
    validate_run_result(obj)
    obj["metrics"]["mqar_accuracy"] = "high"
    with pytest.raises(ValueError, match="mqar_accuracy"):
        validate_run_result(obj)
