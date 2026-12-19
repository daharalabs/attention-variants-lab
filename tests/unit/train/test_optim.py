"""Tests for the optimiser grouping and the warmup + cosine schedule."""

from __future__ import annotations

import itertools
from collections.abc import Callable
from typing import Any

import pytest
import torch
from torch import nn

from _kwargs import MIXER_TEST_KWARGS
from attnlab.attention.base import Mixer
from attnlab.models.config import ModelConfig
from attnlab.models.decoder import DecoderLM
from attnlab.positional.base import PositionalScheme
from attnlab.train.config import OptimConfig
from attnlab.train.optim import build_optimizer, decay_parameter_names, lr_at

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


def _hybrid(positional: str, layers: dict[str, tuple[str, dict[str, Any], str]]) -> DecoderLM:
    """A tiny model with one layer per entry of ``layers`` (symbol -> mixer, kwargs, positional)."""
    cfg = ModelConfig(
        vocab_size=64,
        d_model=32,
        n_layers=len(layers),
        n_heads=4,
        n_kv_heads=2,
        head_dim=8,
        max_seq_len=16,
        pattern="".join(layers),
        pattern_map={sym: spec[0] for sym, spec in layers.items()},
        pattern_kwargs={sym: spec[1] for sym, spec in layers.items()},
        pattern_positional={sym: spec[2] for sym, spec in layers.items()},
        positional=positional,
        positional_kwargs={"max_relative": 4} if positional == "shaw" else {},
    )
    return DecoderLM(cfg)


def _role_models() -> list[DecoderLM]:
    """Models that between them hold every kind of parameter the rule has to classify."""
    kw = MIXER_TEST_KWARGS
    return [
        # sink logits, differential lambdas, a learned position table
        _hybrid(
            "learned", {"A": ("mha", {"sink_logit": True}, "learned"), "B": ("diff", {}, "learned")}
        ),
        # the T5 bias table
        _hybrid("t5", {"A": ("mha", {}, "t5"), "B": ("gqa", {}, "t5")}),
        # Shaw tables live inside each layer's mixer
        _hybrid("shaw", {"A": ("mha", {}, "shaw"), "B": ("gqa", {}, "shaw")}),
        # NSA, CSA, and the recurrent families (A_log, dt_bias, short convolutions, gate biases)
        _hybrid(
            "rope",
            {
                "N": ("nsa", kw["nsa"], "rope"),
                "C": ("csa", kw["csa"], "rope"),
                "D": ("gated_deltanet", kw["gated_deltanet"], "nope"),
                "E": ("kda", kw["kda"], "nope"),
                "G": ("gla", kw["gla"], "nope"),
            },
        ),
    ]


def _projection_weight_names(model: nn.Module) -> set[str]:
    """Independent restatement of the rule: Linear/Conv1d weights outside a positional scheme."""
    inside_scheme = {
        id(inner)
        for scheme in model.modules()
        if isinstance(scheme, PositionalScheme)
        for inner in scheme.modules()
    }
    names = set()
    for module_name, module in model.named_modules():
        if isinstance(module, nn.Linear | nn.Conv1d) and id(module) not in inside_scheme:
            names.add(f"{module_name}.weight")
    return names


def test_decay_rule_by_role() -> None:
    models = _role_models()
    seen: set[str] = set()
    for model in models:
        decayed, not_decayed = decay_parameter_names(model, decay_token_embedding=False)
        all_names = [n for n, _ in model.named_parameters()]
        assert set(decayed).isdisjoint(not_decayed)
        assert sorted(decayed + not_decayed) == sorted(all_names)  # exact cover, each name once
        assert set(decayed) == _projection_weight_names(model)
        assert "tok_emb.weight" in not_decayed
        seen.update(not_decayed)

    def has(suffix: str) -> bool:
        return any(name.endswith(suffix) for name in seen)

    for suffix in (
        "tok_emb.weight",
        "positionals.learned.table.weight",
        "positionals.t5.table.weight",
        "pos.w_k",
        "pos.w_v",
        "sink_logit",
        "lambda_q1",
        "A_log",
        "dt_bias",
        "cmp_pos_k",
        "cmp_pos_v",
        "kv_comp.B_a",
        "kv_comp.B_b",
        "W_alpha2.bias",
        "norm1.weight",
        "final_norm.weight",
    ):
        assert has(suffix), f"{suffix} should be in the no-decay set of some test model"
    # a short convolution is a projection: it does decay
    decayed_all = {
        n for m in models for n in decay_parameter_names(m, decay_token_embedding=False)[0]
    }
    assert any(n.endswith("conv_q.conv.weight") for n in decayed_all)


def test_token_embedding_decays_only_when_asked() -> None:
    model = _model()
    off, off_plain = decay_parameter_names(model, decay_token_embedding=False)
    on, on_plain = decay_parameter_names(model, decay_token_embedding=True)
    assert "tok_emb.weight" in off_plain
    assert set(on) - set(off) == {"tok_emb.weight"}
    assert set(off_plain) - set(on_plain) == {"tok_emb.weight"}


# Bare matrix-shaped parameters a mixer registers itself and that are deliberately not decayed.
# A new mixer adding one fails the test below until it is listed here (a conscious choice).
NO_DECAY_MATRIX_SUFFIXES = ("cmp_pos_k", "cmp_pos_v", "B_a", "B_b")


def test_every_bare_matrix_parameter_is_a_conscious_choice(
    make_mixer: Callable[..., Mixer], mixer_name: str
) -> None:
    mixer = make_mixer(mixer_name)
    projections = _projection_weight_names(mixer)
    for name, param in mixer.named_parameters():
        if param.ndim >= 2 and name not in projections:
            assert name.endswith(NO_DECAY_MATRIX_SUFFIXES), (
                f"{mixer_name}: matrix parameter {name!r} is neither a Linear/Conv1d weight nor "
                "listed in NO_DECAY_MATRIX_SUFFIXES; decide whether it should be weight-decayed"
            )


def test_optimizer_groups_match_decay_parameter_names() -> None:
    for decay_embedding in (False, True):
        for model in _role_models():
            cfg = OptimConfig(weight_decay=0.1, decay_token_embedding=decay_embedding)
            opt = build_optimizer(model, cfg)
            by_id = {id(p): n for n, p in model.named_parameters()}
            grouped = {
                wd: {
                    by_id[id(p)]
                    for g in opt.param_groups
                    if g["weight_decay"] == wd
                    for p in g["params"]
                }
                for wd in (0.1, 0.0)
            }
            decayed, not_decayed = decay_parameter_names(
                model, decay_token_embedding=decay_embedding
            )
            assert grouped[0.1] == set(decayed)
            assert grouped[0.0] == set(not_decayed)


def test_optimizer_uses_config_values() -> None:
    cfg = OptimConfig(lr=2e-3, betas=(0.8, 0.9), weight_decay=0.05)
    opt = build_optimizer(_model(), cfg)
    assert isinstance(opt, torch.optim.AdamW)
    for group in opt.param_groups:
        assert group["lr"] == 2e-3
        assert group["betas"] == (0.8, 0.9)
    assert {g["weight_decay"] for g in opt.param_groups} == {0.05, 0.0}
