"""Tests for the optimiser grouping and the warmup + cosine schedule."""

from __future__ import annotations

import itertools

import pytest
import torch

from attnlab.models.config import ModelConfig
from attnlab.models.decoder import DecoderLM
from attnlab.train.config import OptimConfig
from attnlab.train.optim import build_optimizer, lr_at

pytestmark = pytest.mark.unit


def _lr(step: int) -> float:
    """Peak 1e-3, 10 warmup steps, 100 steps in all, decaying to 1e-4."""
    return lr_at(step, base_lr=1e-3, warmup_steps=10, max_steps=100, min_lr_ratio=0.1)


def test_lr_schedule_points() -> None:
    assert _lr(0) == pytest.approx(1e-3 / 10)
    assert _lr(9) == pytest.approx(1e-3)
    assert _lr(10) == pytest.approx(1e-3)  # cosine starts at the peak
    assert _lr(100) == pytest.approx(1e-4)
    assert _lr(10_000) == pytest.approx(1e-4)  # clamped after the end
    midpoint = _lr(55)  # progress = 0.5, cos(pi/2) = 0
    assert midpoint == pytest.approx(1e-4 + 0.5 * (1e-3 - 1e-4))


def test_lr_is_monotone_after_warmup() -> None:
    lrs = [_lr(s) for s in range(10, 101)]
    assert all(a >= b for a, b in itertools.pairwise(lrs))
    warm = [_lr(s) for s in range(10)]
    assert all(a < b for a, b in itertools.pairwise(warm))


def test_lr_without_warmup_or_decay_window() -> None:
    assert lr_at(0, base_lr=1.0, warmup_steps=0, max_steps=10, min_lr_ratio=0.5) == 1.0
    # warmup as long as the run: no decay window, the schedule ends at the minimum
    assert lr_at(10, base_lr=1.0, warmup_steps=10, max_steps=10, min_lr_ratio=0.5) == (
        pytest.approx(0.5)
    )


def _model(**mixer_kwargs: object) -> DecoderLM:
    cfg = ModelConfig(
        vocab_size=64,
        d_model=32,
        n_layers=2,
        n_heads=4,
        head_dim=8,
        max_seq_len=16,
        mixer_kwargs=dict(mixer_kwargs),
    )
    return DecoderLM(cfg)


def test_no_decay_on_norms_and_sinks() -> None:
    model = _model(sink_logit=True)
    opt = build_optimizer(model, OptimConfig(weight_decay=0.1))
    decayed = {id(p) for g in opt.param_groups if g["weight_decay"] > 0 for p in g["params"]}
    plain = {id(p) for g in opt.param_groups if g["weight_decay"] == 0 for p in g["params"]}
    assert decayed.isdisjoint(plain)
    named = dict(model.named_parameters())
    assert any(n.endswith("sink_logit") for n in named)
    for name, p in named.items():
        if p.ndim >= 2:
            assert id(p) in decayed, name
        else:
            assert id(p) in plain, name  # RMSNorm gains and sink logits
    assert len(decayed) + len(plain) == len(named)  # every parameter appears exactly once


def test_optimizer_uses_config_values() -> None:
    cfg = OptimConfig(lr=2e-3, betas=(0.8, 0.9), weight_decay=0.05)
    opt = build_optimizer(_model(), cfg)
    assert isinstance(opt, torch.optim.AdamW)
    for group in opt.param_groups:
        assert group["lr"] == 2e-3
        assert group["betas"] == (0.8, 0.9)
    assert {g["weight_decay"] for g in opt.param_groups} == {0.05, 0.0}
