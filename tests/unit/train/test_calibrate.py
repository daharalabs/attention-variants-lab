"""Tests for the pure calibration arithmetic: throughput, projected cost, run overrides."""

from __future__ import annotations

from typing import Any

import pytest

from attnlab.train.calibrate import (
    MODAL_H100_USD_PER_S,
    CostProjection,
    calibration_overrides,
    project_cost,
    steady_tokens_per_s,
)

pytestmark = pytest.mark.unit


def _result(seconds: list[float | None], steps: list[int]) -> dict[str, Any]:
    """A result dict with 8 tokens per update (batch 2, seq 4, grad_accum 1)."""
    history = [
        {"step": s, "train_loss": 1.0, "train_loss_avg": 1.0, "val_loss": None, "lr": 1e-3}
        | {"train_seconds": t}
        for s, t in zip(steps, seconds, strict=True)
    ]
    return {
        "config": {
            "data": {"data_dir": "d", "seq_len": 4, "batch_size": 2},
            "train": {"grad_accum": 1},
        },
        "metrics": {"history": history},
    }


def test_price_constant_is_the_modal_h100_rate() -> None:
    assert MODAL_H100_USD_PER_S == 0.001192


def test_project_cost_arithmetic() -> None:
    projection = project_cost(100_000_000, 200_000.0)
    assert isinstance(projection, CostProjection)
    assert projection.token_budget == 100_000_000
    assert projection.tokens_per_s == 200_000.0
    assert projection.train_seconds == pytest.approx(500.0)
    assert projection.usd == pytest.approx(0.596)


def test_project_cost_takes_another_rate() -> None:
    assert project_cost(1_000, 100.0, usd_per_s=0.5).usd == pytest.approx(5.0)


def test_project_cost_rejects_a_non_positive_throughput() -> None:
    with pytest.raises(ValueError, match="tokens_per_s"):
        project_cost(1_000, 0.0)


def test_steady_throughput_skips_warmup() -> None:
    result = _result([None, 10.0, 11.0, 12.0, 13.0], [0, 2, 4, 6, 8])
    # tokens from step 2 to step 8: (8 - 2) * 8 = 48, over 13.0 - 10.0 = 3.0 s
    assert steady_tokens_per_s(result, skip_steps=2) == pytest.approx(16.0)


def test_steady_throughput_counts_grad_accum() -> None:
    result = _result([None, 10.0, 12.0], [0, 2, 4])
    result["config"]["train"]["grad_accum"] = 3  # 24 tokens per update
    assert steady_tokens_per_s(result, skip_steps=2) == pytest.approx((4 - 2) * 24 / 2.0)


def test_steady_throughput_with_no_skip_ignores_the_untimed_first_entry() -> None:
    result = _result([None, 10.0, 12.0], [0, 2, 4])
    assert steady_tokens_per_s(result, skip_steps=0) == pytest.approx(2 * 8 / 2.0)


@pytest.mark.parametrize(
    ("seconds", "steps", "skip"),
    [
        ([None, 10.0, 11.0], [0, 2, 4], 3),  # only the entry at step 4 is left
        ([None, None, None], [0, 2, 4], 0),  # nothing timed
        ([None, 10.0], [0, 2], 0),  # one timed entry
    ],
)
def test_steady_throughput_needs_two_timed_entries(
    seconds: list[float | None], steps: list[int], skip: int
) -> None:
    with pytest.raises(ValueError, match="two timed"):
        steady_tokens_per_s(_result(seconds, steps), skip_steps=skip)


def test_steady_throughput_rejects_a_clock_that_did_not_advance() -> None:
    with pytest.raises(ValueError, match="advance"):
        steady_tokens_per_s(_result([None, 5.0, 5.0], [0, 2, 4]), skip_steps=2)


def test_calibration_overrides() -> None:
    assert calibration_overrides("mha_rope_seed0", 200) == [
        "run=mha_rope_seed0_calibrate",
        "train.max_steps=200",
        "train.eval_every=50",
        "train.eval_batches=2",
        "train.checkpoint_every=0",
    ]


def test_calibration_overrides_keep_eval_every_at_least_one() -> None:
    assert "train.eval_every=1" in calibration_overrides("r", 2)
