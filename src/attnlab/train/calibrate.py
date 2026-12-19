"""Calibration arithmetic: how fast a run trains and what a token budget would cost.

A paid sweep is priced before it starts. A short calibration run on the real GPU measures the
steady training throughput; this module turns that into tokens per second and projects the
cost of a larger token budget. It is pure Python (no ``modal``, no GPU), so the arithmetic is
tested on a laptop; ``scripts/modal_train.py`` is the thin launcher around it.

The projection is *training time only*. Container start-up, evaluation and checkpoint time are
not in it; whoever prices a batch adds them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# Modal's price of one H100 second, from the design doc's cost section (about $4.29 an hour on
# 2026-12-18). Prices change: re-check before pricing a batch.
MODAL_H100_USD_PER_S = 0.001192


@dataclass(frozen=True)
class CostProjection:
    """What training ``token_budget`` tokens would take at ``tokens_per_s``.

    ``train_seconds`` is ``token_budget / tokens_per_s`` and ``usd`` is that many seconds at the
    price given to :func:`project_cost`.
    """

    token_budget: int
    tokens_per_s: float
    train_seconds: float
    usd: float


def steady_tokens_per_s(result: dict[str, Any], *, skip_steps: int) -> float:
    """Steady-state training tokens per second, from a run's result JSON.

    The first updates of a run are slow (CUDA start-up, allocator warm-up, kernel
    auto-tuning), so they are left out: the measurement starts at the first history entry whose
    ``step`` is at least ``skip_steps`` and ends at the last entry. It divides the tokens
    trained between them (updates times ``batch_size * seq_len * grad_accum``) by the
    difference of their ``train_seconds``, which excludes validation and checkpointing.

    Raises:
        ValueError: fewer than two history entries at or after ``skip_steps`` carry a
            ``train_seconds``, or the clock did not advance between them.
    """
    config = result["config"]
    tokens_per_update = (
        config["data"]["batch_size"] * config["data"]["seq_len"] * config["train"]["grad_accum"]
    )
    timed = [
        entry
        for entry in result["metrics"]["history"]
        if entry["step"] >= skip_steps and entry.get("train_seconds") is not None
    ]
    if len(timed) < 2:
        raise ValueError(
            f"need at least two timed history entries at or after step {skip_steps} to measure "
            f"throughput, found {len(timed)} (raise train.max_steps or lower the skip)"
        )
    first, last = timed[0], timed[-1]
    seconds = last["train_seconds"] - first["train_seconds"]
    if seconds <= 0:
        raise ValueError(
            f"train_seconds did not advance between step {first['step']} and step {last['step']}"
        )
    return (last["step"] - first["step"]) * tokens_per_update / seconds


def project_cost(
    token_budget: int, tokens_per_s: float, usd_per_s: float = MODAL_H100_USD_PER_S
) -> CostProjection:
    """Training time and price of ``token_budget`` tokens at ``tokens_per_s`` (training only)."""
    if tokens_per_s <= 0:
        raise ValueError(f"tokens_per_s must be positive, got {tokens_per_s}")
    seconds = token_budget / tokens_per_s
    return CostProjection(
        token_budget=token_budget,
        tokens_per_s=tokens_per_s,
        train_seconds=seconds,
        usd=seconds * usd_per_s,
    )


def calibration_overrides(run: str, steps: int) -> list[str]:
    """Config overrides that turn any run into a short calibration of ``steps`` updates.

    The run is renamed ``<run>_calibrate`` so its result never collides with the real run's.
    Evaluation happens four times (cheap: two batches) so that the history holds several timed
    entries, and no periodic checkpoint is written.
    """
    return [
        f"run={run}_calibrate",
        f"train.max_steps={steps}",
        f"train.eval_every={max(steps // 4, 1)}",
        "train.eval_batches=2",
        "train.checkpoint_every=0",
    ]
