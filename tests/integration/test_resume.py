"""Integration: a run killed after a checkpoint resumes and ends with the same numbers."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor

from attnlab.data.shards import meta_sha256
from attnlab.models.decoder import DecoderLM
from attnlab.train import loop
from attnlab.train.__main__ import main
from attnlab.train.checkpoint import restore_training, save_checkpoint
from attnlab.train.config import RunConfig, load_config
from attnlab.train.loop import train
from attnlab.train.optim import build_optimizer

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]
SMOKE = ROOT / "configs" / "smoke.yaml"
FIXTURE = ROOT / "tests" / "fixtures" / "tiny_corpus"

# Eight updates, evaluating every 4 and checkpointing every 3: the checkpoint at step 6 falls in
# the middle of the second eval window (updates 5 and 6 are in it, 7 and 8 are not yet run).
MID_INTERVAL = ("train.max_steps=8", "train.eval_every=4", "train.checkpoint_every=3")


class _Preempted(Exception):
    """Stands in for a killed process: raised from ``on_checkpoint`` after a save."""


def _stop_after(step: int) -> Callable[[Path], None]:
    def hook(path: Path) -> None:
        if path.name == f"step_{step}.pt":
            raise _Preempted

    return hook


def _smoke(root: Path, *overrides: str) -> RunConfig:
    return load_config(
        SMOKE,
        [
            f"data.data_dir={FIXTURE}",
            f"results_dir={root / 'results'}",
            f"checkpoint_dir={root / 'checkpoints'}",
            *overrides,
        ],
    )


def _read(path: Path) -> dict[str, Any]:
    obj: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return obj


def _interrupted(root: Path, *overrides: str, stop: int = 6) -> RunConfig:
    """Start a run in ``root`` and kill it right after its checkpoint at ``stop``."""
    cfg = _smoke(root, *overrides)
    with pytest.raises(_Preempted):
        train(cfg, on_checkpoint=_stop_after(stop))
    assert not (root / "results").exists()  # a killed run writes no result
    return cfg


def _assert_same_run(resumed: dict[str, Any], reference: dict[str, Any]) -> None:
    a, b = resumed["metrics"], reference["metrics"]
    for key in ("final_train_loss", "final_val_loss", "final_train_loss_avg"):
        assert a[key] == pytest.approx(b[key], abs=1e-6), key
    assert a["tokens_seen"] == b["tokens_seen"]
    assert [h["step"] for h in a["history"]] == [h["step"] for h in b["history"]]
    for got, want in zip(a["history"], b["history"], strict=True):
        for key in ("train_loss", "train_loss_avg", "lr"):
            assert got[key] == pytest.approx(want[key], abs=1e-6), (got["step"], key)
        if want["val_loss"] is None:
            assert got["val_loss"] is None
        else:
            assert got["val_loss"] == pytest.approx(want["val_loss"], abs=1e-6), got["step"]


def test_resume_mid_interval_matches_uninterrupted(tmp_path: Path) -> None:
    cfg = _interrupted(tmp_path / "a", *MID_INTERVAL)
    cfg.resume_from = "latest"
    resumed = _read(train(cfg))
    reference = _read(train(_smoke(tmp_path / "b", *MID_INTERVAL)))

    _assert_same_run(resumed, reference)
    # the window of the second interval holds updates 5..8, two of them run before the kill
    assert resumed["metrics"]["history"][-1]["train_loss_avg"] != pytest.approx(
        resumed["metrics"]["history"][-1]["train_loss"], abs=1e-9
    )
    ckpt_dir = tmp_path / "a" / "checkpoints" / "smoke" / "smoke"
    (entry,) = resumed["resumes"]
    assert (entry["step"], entry["checkpoint"]) == (6, str(ckpt_dir / "step_6.pt"))
    assert entry["git_commit"] == resumed["git_commit"]  # this session's provenance
    assert entry["git_dirty"] == resumed["git_dirty"]
    assert entry["data_meta_sha256"] == meta_sha256(FIXTURE) == resumed["data_meta_sha256"]
    assert reference["resumes"] == []
    # the training clock continues across the restart instead of starting again at zero
    seconds = [h["train_seconds"] for h in resumed["metrics"]["history"][1:]]
    assert seconds == sorted(set(seconds))


def test_resume_from_an_explicit_path(tmp_path: Path) -> None:
    cfg = _interrupted(tmp_path / "a", *MID_INTERVAL)
    step_3 = tmp_path / "a" / "checkpoints" / "smoke" / "smoke" / "step_3.pt"
    cfg.resume_from = str(step_3)  # an older checkpoint: the run redoes updates 4..8
    resumed = _read(train(cfg))
    reference = _read(train(_smoke(tmp_path / "b", *MID_INTERVAL)))
    _assert_same_run(resumed, reference)
    assert [(r["step"], r["checkpoint"]) for r in resumed["resumes"]] == [(3, str(step_3))]


def test_resumed_twice_lists_both_resumes(tmp_path: Path) -> None:
    cfg = _interrupted(tmp_path / "a", *MID_INTERVAL, stop=3)
    cfg.resume_from = "latest"
    with pytest.raises(_Preempted):
        train(cfg, on_checkpoint=_stop_after(6))
    resumed = _read(train(cfg))
    reference = _read(train(_smoke(tmp_path / "b", *MID_INTERVAL)))
    _assert_same_run(resumed, reference)
    assert [r["step"] for r in resumed["resumes"]] == [3, 6]


def test_resume_from_the_final_checkpoint_runs_no_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    done_path = train(_smoke(tmp_path, *MID_INTERVAL))
    done = _read(done_path)
    done_path.unlink()  # the run's result is gone, its checkpoints are not
    calls: list[int] = []
    real = loop.forward_loss

    def counting(*args: Any, **kwargs: Any) -> tuple[Tensor, Tensor]:
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(loop, "forward_loss", counting)
    resumed = _read(train(_smoke(tmp_path, *MID_INTERVAL, "resume_from=latest")))
    assert calls == []
    _assert_same_run(resumed, done)
    assert [(r["step"], r["checkpoint"]) for r in resumed["resumes"]] == [(8, done["checkpoint"])]


def test_latest_without_checkpoint_starts_fresh(tmp_path: Path) -> None:
    obj = _read(train(_smoke(tmp_path, "train.max_steps=4", "resume_from=latest")))
    assert obj["resumes"] == []
    assert obj["config"]["resume_from"] == "latest"


def test_missing_explicit_checkpoint_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []
    real = loop.forward_loss

    def counting(*args: Any, **kwargs: Any) -> tuple[Tensor, Tensor]:
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(loop, "forward_loss", counting)
    cfg = _smoke(tmp_path, f"resume_from={tmp_path / 'nope.pt'}")
    with pytest.raises(FileNotFoundError, match=r"nope\.pt"):
        train(cfg)
    assert calls == []


@pytest.mark.parametrize(
    ("override", "named"),
    [
        ("optim.lr=0.002", "optim.lr"),
        ("train.max_steps=12", "train.max_steps"),
        ("model.mixer=mqa", "model.mixer"),
    ],
)
def test_resume_rejects_changed_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, override: str, named: str
) -> None:
    _interrupted(tmp_path / "a", *MID_INTERVAL)
    ckpt = tmp_path / "a" / "checkpoints" / "smoke" / "smoke" / "step_6.pt"
    before = ckpt.read_bytes()
    calls: list[int] = []
    real = loop.forward_loss

    def counting(*args: Any, **kwargs: Any) -> tuple[Tensor, Tensor]:
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(loop, "forward_loss", counting)
    changed = _smoke(tmp_path / "a", *MID_INTERVAL, override, "resume_from=latest")
    with pytest.raises(ValueError, match=named):
        train(changed)
    assert calls == []  # refused before any update
    assert ckpt.read_bytes() == before
    assert not (tmp_path / "a" / "results").exists()


def test_resume_with_transforms(tmp_path: Path) -> None:
    base = _read(train(_smoke(tmp_path / "base", "train.max_steps=4", "train.eval_every=4")))
    overrides = (
        "train.max_steps=4",
        "train.eval_every=2",
        "train.checkpoint_every=2",
        f"init_from={base['checkpoint']}",
        "transforms=[{name: drope, qk_norm: true}]",
    )
    cfg = _interrupted(tmp_path / "a", *overrides, stop=2)
    cfg.resume_from = "latest"
    resumed = _read(train(cfg))
    reference = _read(train(_smoke(tmp_path / "b", *overrides)))
    _assert_same_run(resumed, reference)
    assert [r["step"] for r in resumed["resumes"]] == [2]
    assert resumed["config"]["transforms"] == [{"name": "drope", "qk_norm": True}]
    assert resumed["config"]["model"]["positional"] == "nope"  # the saved config is transformed
    assert cfg.model.positional == "rope"  # the caller's config still describes the model asked for


def test_resumed_weights_and_optimizer_match_the_uninterrupted_run(tmp_path: Path) -> None:
    cfg = _interrupted(tmp_path / "a", *MID_INTERVAL)
    cfg.resume_from = "latest"
    resumed = _read(train(cfg))
    reference = _read(train(_smoke(tmp_path / "b", *MID_INTERVAL)))

    def load(path: str) -> tuple[DecoderLM, torch.optim.AdamW]:
        model = DecoderLM(cfg.model)
        opt = build_optimizer(model, cfg.optim)
        restore_training(Path(path), model=model, optimizer=opt)
        return model, opt

    (m_a, o_a), (m_b, o_b) = load(resumed["checkpoint"]), load(reference["checkpoint"])
    for (name, p_a), p_b in zip(m_a.named_parameters(), m_b.parameters(), strict=True):
        assert torch.allclose(p_a, p_b, atol=1e-6), name
    state_a, state_b = o_a.state_dict()["state"], o_b.state_dict()["state"]
    assert state_a.keys() == state_b.keys()
    assert all(s["step"] == 8 for s in state_a.values())


def test_keep_last_checkpoints_prunes(tmp_path: Path) -> None:
    cfg = _smoke(
        tmp_path,
        "train.max_steps=8",
        "train.eval_every=4",
        "train.checkpoint_every=2",
        "train.keep_last_checkpoints=1",
    )
    train(cfg)
    ckpt_dir = tmp_path / "checkpoints" / "smoke" / "smoke"
    assert sorted(p.name for p in ckpt_dir.iterdir()) == ["final.pt", "step_6.pt"]


def test_on_checkpoint_sees_every_save_after_pruning(tmp_path: Path) -> None:
    seen: list[tuple[str, list[str]]] = []

    def hook(path: Path) -> None:
        seen.append((path.name, sorted(p.name for p in path.parent.iterdir())))

    cfg = _smoke(
        tmp_path,
        "train.max_steps=6",
        "train.eval_every=3",
        "train.checkpoint_every=2",
        "train.keep_last_checkpoints=1",
    )
    train(cfg, on_checkpoint=hook)
    assert seen == [
        ("step_2.pt", ["step_2.pt"]),
        ("step_4.pt", ["step_4.pt"]),  # step_2.pt was pruned before the hook ran
        ("final.pt", ["final.pt", "step_4.pt"]),
    ]


def test_cli_resume_flag(tmp_path: Path) -> None:
    code = main(
        [
            "--config",
            str(SMOKE),
            "--set",
            f"data.data_dir={FIXTURE}",
            f"results_dir={tmp_path / 'results'}",
            f"checkpoint_dir={tmp_path / 'checkpoints'}",
            "train.max_steps=3",
            "train.eval_every=3",
            "--resume",
            "latest",
        ]
    )
    assert code == 0
    obj = _read(tmp_path / "results" / "smoke" / "smoke.json")
    assert obj["config"]["resume_from"] == "latest"
    assert obj["resumes"] == []


def test_pruning_keeps_the_file_just_written_after_a_resume_from_an_older_one(
    tmp_path: Path,
) -> None:
    # A stale step_14.pt (left by an earlier attempt) outranks every file this run writes, so
    # with keep_last_checkpoints=1 the pruning would pick the file just written as the one to
    # delete. It must be protected.
    overrides = (
        "train.max_steps=8",
        "train.eval_every=4",
        "train.checkpoint_every=2",
        "train.keep_last_checkpoints=1",
    )
    cfg = _interrupted(tmp_path, *overrides, stop=4)
    run_dir = tmp_path / "checkpoints" / "smoke" / "smoke"
    assert sorted(p.name for p in run_dir.iterdir()) == ["step_4.pt"]
    (run_dir / "step_14.pt").write_bytes((run_dir / "step_4.pt").read_bytes())
    cfg.resume_from = str(run_dir / "step_4.pt")
    seen: list[tuple[str, bool]] = []
    train(cfg, on_checkpoint=lambda p: seen.append((p.name, p.is_file())))
    assert seen == [("step_6.pt", True), ("final.pt", True)]
    assert (run_dir / "step_6.pt").is_file()


def test_checkpoint_without_loop_state_cannot_be_resumed(tmp_path: Path) -> None:
    cfg = _smoke(tmp_path, *MID_INTERVAL)
    model = DecoderLM(cfg.model)
    run_dir = tmp_path / "checkpoints" / "smoke" / "smoke"
    save_checkpoint(
        run_dir / "step_3.pt",
        model=model,
        optimizer=build_optimizer(model, cfg.optim),
        step=3,
        cfg=cfg,
    )
    cfg.resume_from = "latest"
    with pytest.raises(ValueError, match=r"step_3\.pt.*loop state"):
        train(cfg)
    assert not (tmp_path / "results").exists()
