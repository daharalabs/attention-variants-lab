"""Integration: a checkpoint restores the model exactly and the optimiser state with it."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from attnlab.models.config import ModelConfig
from attnlab.models.decoder import DecoderLM
from attnlab.train.checkpoint import (
    latest_checkpoint,
    load_checkpoint,
    prune_checkpoints,
    restore_training,
    save_checkpoint,
)
from attnlab.train.config import DataConfig, OptimConfig, RunConfig, TrainConfig
from attnlab.train.optim import build_optimizer

pytestmark = pytest.mark.integration

MODEL = ModelConfig(vocab_size=64, d_model=32, n_layers=2, n_heads=4, head_dim=8, max_seq_len=16)


def _cfg() -> RunConfig:
    return RunConfig(
        experiment="exp",
        run="r0",
        seed=1,
        model=MODEL,
        data=DataConfig(data_dir="unused", seq_len=8, batch_size=2),
        optim=OptimConfig(lr=1e-2, warmup_steps=1),
        train=TrainConfig(max_steps=3, eval_every=3, eval_batches=1),
    )


def _train_steps(model: DecoderLM, opt: torch.optim.AdamW, n: int) -> None:
    gen = torch.Generator().manual_seed(0)
    for _ in range(n):
        x = torch.randint(0, 64, (2, 8), generator=gen)
        y = torch.randint(0, 64, (2, 8), generator=gen)
        loss = F.cross_entropy(model(x).logits.reshape(-1, 64), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()


def test_checkpoint_roundtrip_identical_logits(tmp_path: Path) -> None:
    cfg = _cfg()
    torch.manual_seed(0)
    model = DecoderLM(MODEL)
    opt = build_optimizer(model, cfg.optim)
    _train_steps(model, opt, 3)
    path = tmp_path / "nested" / "ckpt.pt"
    save_checkpoint(path, model=model, optimizer=opt, step=3, cfg=cfg)

    torch.manual_seed(123)  # a different init, so equality below is not an accident
    fresh = DecoderLM(MODEL)
    fresh_opt = build_optimizer(fresh, cfg.optim)
    step, saved = load_checkpoint(path, model=fresh, optimizer=fresh_opt)

    assert step == 3
    assert saved == cfg.to_dict()
    tokens = torch.randint(0, 64, (2, 8))
    model.eval()
    fresh.eval()
    assert torch.equal(model(tokens).logits, fresh(tokens).logits)
    # optimiser state restored: Adam's step counter and moments resume where they stopped
    first_param = next(iter(model.parameters()))
    old_state = opt.state[first_param]
    new_state = fresh_opt.state[next(iter(fresh.parameters()))]
    assert new_state["step"].item() == 3
    assert torch.equal(new_state["exp_avg"], old_state["exp_avg"])
    assert torch.equal(new_state["exp_avg_sq"], old_state["exp_avg_sq"])


def test_load_without_optimizer_restores_weights_only(tmp_path: Path) -> None:
    cfg = _cfg()
    torch.manual_seed(0)
    model = DecoderLM(MODEL)
    opt = build_optimizer(model, cfg.optim)
    save_checkpoint(tmp_path / "c.pt", model=model, optimizer=opt, step=0, cfg=cfg)
    fresh = DecoderLM(MODEL)
    step, _ = load_checkpoint(tmp_path / "c.pt", model=fresh)
    assert step == 0
    for (name, a), (_, b) in zip(
        model.state_dict().items(), fresh.state_dict().items(), strict=True
    ):
        assert torch.equal(a, b), name


def test_checkpoint_loads_with_weights_only(tmp_path: Path) -> None:
    cfg = _cfg()
    model = DecoderLM(MODEL)
    opt = build_optimizer(model, cfg.optim)
    save_checkpoint(tmp_path / "c.pt", model=model, optimizer=opt, step=7, cfg=cfg)
    blob = torch.load(tmp_path / "c.pt", map_location="cpu", weights_only=True)
    assert blob["step"] == 7
    assert set(blob) == {"model", "optimizer", "step", "config", "loop_state"}


def _saved(path: Path, *, loop_state: dict[str, Any] | None = None) -> RunConfig:
    cfg = _cfg()
    model = DecoderLM(MODEL)
    opt = build_optimizer(model, cfg.optim)
    save_checkpoint(path, model=model, optimizer=opt, step=3, cfg=cfg, loop_state=loop_state)
    return cfg


def test_loop_state_roundtrip(tmp_path: Path) -> None:
    state = {
        "history": [{"step": 0, "train_loss": 4.5, "val_loss": None, "lr": 1e-3}],
        "interval_loss_sum": 1.5,
        "interval_updates": 3,
        "resumes": [{"step": 2, "checkpoint": "a/step_2.pt"}],
    }
    cfg = _saved(tmp_path / "c.pt", loop_state=state)
    model = DecoderLM(MODEL)
    opt = build_optimizer(model, cfg.optim)
    step, saved_cfg, loop_state = restore_training(tmp_path / "c.pt", model=model, optimizer=opt)
    assert step == 3
    assert saved_cfg == cfg.to_dict()
    assert loop_state == state


def test_restore_returns_empty_state_for_old_checkpoints(tmp_path: Path) -> None:
    cfg = _cfg()
    model = DecoderLM(MODEL)
    opt = build_optimizer(model, cfg.optim)
    old = {
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
        "step": 5,
        "config": cfg.to_dict(),
    }  # the layout before loop state existed
    torch.save(old, tmp_path / "old.pt")
    step, _, loop_state = restore_training(tmp_path / "old.pt", model=model, optimizer=opt)
    assert (step, loop_state) == (5, {})
    _saved(tmp_path / "none.pt")  # saved without any loop state
    assert restore_training(tmp_path / "none.pt", model=model, optimizer=opt)[2] == {}


def test_restore_validates_the_config_before_touching_the_model(tmp_path: Path) -> None:
    cfg = _saved(tmp_path / "c.pt")
    other = DecoderLM(MODEL)
    before = [p.clone() for p in other.parameters()]

    def refuse(saved: dict[str, Any]) -> None:
        assert saved == cfg.to_dict()
        raise ValueError("config differs")

    with pytest.raises(ValueError, match="config differs"):
        restore_training(
            tmp_path / "c.pt",
            model=other,
            optimizer=build_optimizer(other, cfg.optim),
            check_config=refuse,
        )
    assert all(torch.equal(a, b) for a, b in zip(before, other.parameters(), strict=True))


def _touch(directory: Path, *names: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name in names:
        (directory / name).write_bytes(b"x")


def test_latest_checkpoint_order(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    assert latest_checkpoint(run_dir) is None  # a directory that does not exist
    run_dir.mkdir()
    assert latest_checkpoint(run_dir) is None  # an empty one
    _touch(run_dir, "step_2.pt", "step_10.pt", "step_9.pt.tmp", "notes.txt", "step_x.pt")
    assert latest_checkpoint(run_dir) == run_dir / "step_10.pt"  # numeric, not alphabetical
    _touch(run_dir, "final.pt")
    assert latest_checkpoint(run_dir) == run_dir / "final.pt"


def test_prune_keeps_the_newest(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    _touch(run_dir, "step_2.pt", "step_4.pt", "step_6.pt", "step_8.pt.tmp", "final.pt")
    removed = prune_checkpoints(run_dir, 1)
    assert sorted(p.name for p in removed) == ["step_2.pt", "step_4.pt"]
    assert sorted(p.name for p in run_dir.iterdir()) == ["final.pt", "step_6.pt", "step_8.pt.tmp"]
    assert prune_checkpoints(run_dir, 1) == []  # nothing left to delete


def test_prune_zero_keeps_everything(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    _touch(run_dir, "step_2.pt", "step_4.pt")
    assert prune_checkpoints(run_dir, 0) == []
    assert len(list(run_dir.iterdir())) == 2
    assert prune_checkpoints(tmp_path / "missing", 2) == []


def test_a_failed_save_leaves_the_previous_checkpoint_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run"
    cfg = _cfg()
    model = DecoderLM(MODEL)
    opt = build_optimizer(model, cfg.optim)
    save_checkpoint(run_dir / "step_3.pt", model=model, optimizer=opt, step=3, cfg=cfg)
    before = (run_dir / "step_3.pt").read_bytes()

    real_save = torch.save

    def dying_save(obj: Any, f: Any, *args: Any, **kwargs: Any) -> None:
        Path(f).write_bytes(b"half a checkpoint")  # the process is killed mid-write
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", dying_save)
    with pytest.raises(OSError, match="disk full"):
        save_checkpoint(run_dir / "step_6.pt", model=model, optimizer=opt, step=6, cfg=cfg)
    monkeypatch.setattr(torch, "save", real_save)

    assert not (run_dir / "step_6.pt").exists()
    assert latest_checkpoint(run_dir) == run_dir / "step_3.pt"  # the .tmp is never a candidate
    assert (run_dir / "step_3.pt").read_bytes() == before
    step, _, _ = restore_training(run_dir / "step_3.pt", model=DecoderLM(MODEL), optimizer=opt)
    assert step == 3


def test_prune_never_deletes_the_protected_path(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    _touch(run_dir, "step_6.pt", "step_9.pt", "step_12.pt", "final.pt")
    removed = prune_checkpoints(run_dir, 1, protect=run_dir / "step_6.pt")
    assert [p.name for p in removed] == ["step_9.pt"]
    assert sorted(p.name for p in run_dir.iterdir()) == ["final.pt", "step_12.pt", "step_6.pt"]
