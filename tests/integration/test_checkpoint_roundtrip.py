"""Integration: a checkpoint restores the model exactly and the optimiser state with it."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from attnlab.models.config import ModelConfig
from attnlab.models.decoder import DecoderLM
from attnlab.train.checkpoint import load_checkpoint, save_checkpoint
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
    assert set(blob) == {"model", "optimizer", "step", "config"}
