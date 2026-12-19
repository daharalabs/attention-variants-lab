"""Integration: the loop stops on the first non-finite loss or gradient, and logs a window mean."""

from __future__ import annotations

import json
import statistics
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor

from attnlab.models.decoder import DecoderLM
from attnlab.train import loop
from attnlab.train.config import RunConfig, load_config
from attnlab.train.loop import DivergedError, train

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]
SMOKE = ROOT / "configs" / "smoke.yaml"
FIXTURE = ROOT / "tests" / "fixtures" / "tiny_corpus"

Transform = Callable[[Tensor, Tensor], tuple[Tensor, Tensor]]


def _smoke(tmp_path: Path, *overrides: str) -> RunConfig:
    return load_config(
        SMOKE,
        [
            f"data.data_dir={FIXTURE}",
            f"results_dir={tmp_path / 'results'}",
            f"checkpoint_dir={tmp_path / 'checkpoints'}",
            *overrides,
        ],
    )


class _Wrapper:
    """Wraps ``forward_loss``: counts calls, records each cross-entropy, can rewrite the loss."""

    def __init__(self, transform: dict[int, Transform] | None = None) -> None:
        self.calls = 0
        self.ce: list[float] = []
        self._transform = transform or {}
        self._real = loop.forward_loss

    def __call__(
        self, model: DecoderLM, x: Tensor, y: Tensor, *, autocast_dtype: torch.dtype | None
    ) -> tuple[Tensor, Tensor]:
        self.calls += 1
        total, ce = self._real(model, x, y, autocast_dtype=autocast_dtype)
        change = self._transform.get(self.calls)
        if change is not None:
            total, ce = change(total, ce)
        self.ce.append(float(ce.detach()))
        return total, ce


def _count_optimizer_steps(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Count calls of ``AdamW.step``: one element per call."""
    steps: list[int] = []
    real_step = torch.optim.AdamW.step

    def counting_step(self: torch.optim.AdamW, *args: Any, **kwargs: Any) -> Any:
        steps.append(1)
        return real_step(self, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", counting_step)
    return steps


def _install(monkeypatch: pytest.MonkeyPatch, wrapper: _Wrapper) -> None:
    monkeypatch.setattr("attnlab.train.loop.forward_loss", wrapper)


def test_nonfinite_loss_raises_at_that_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wrapper = _Wrapper({3: lambda total, ce: (total * float("nan"), ce * float("nan"))})
    _install(monkeypatch, wrapper)
    with pytest.raises(RuntimeError, match="train loss is nan at step 3"):
        train(_smoke(tmp_path))
    assert wrapper.calls == 3
    assert not (tmp_path / "results").exists()


def test_nonfinite_grad_norm_raises_before_the_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # call 3: the reported loss is finite, the gradients are not
    wrapper = _Wrapper({3: lambda total, ce: (ce * torch.tensor(float("inf")), ce)})
    _install(monkeypatch, wrapper)
    steps = _count_optimizer_steps(monkeypatch)
    with pytest.raises(RuntimeError, match=r"gradient norm is (inf|nan) at step 3"):
        train(_smoke(tmp_path))
    assert len(steps) == 2


def test_nonfinite_grad_norm_raises_without_clipping_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wrapper = _Wrapper({2: lambda total, ce: (ce * torch.tensor(float("inf")), ce)})
    _install(monkeypatch, wrapper)
    steps = _count_optimizer_steps(monkeypatch)
    with pytest.raises(RuntimeError, match=r"gradient norm is (inf|nan) at step 2"):
        train(_smoke(tmp_path, "optim.grad_clip=0"))
    assert len(steps) == 1


def test_error_says_the_update_was_not_applied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wrapper = _Wrapper({3: lambda total, ce: (total * float("nan"), ce * float("nan"))})
    _install(monkeypatch, wrapper)
    with pytest.raises(DivergedError) as info:
        train(_smoke(tmp_path))
    assert isinstance(info.value, RuntimeError)  # callers that catch RuntimeError keep working
    assert info.value.step == 3
    message = str(info.value)
    assert "update 3 was not applied" in message
    assert "after 2 updates" in message
    assert "optim.lr" in message
    assert "optim.grad_clip" in message


def test_error_names_the_last_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wrapper = _Wrapper({5: lambda total, ce: (total * float("nan"), ce * float("nan"))})
    _install(monkeypatch, wrapper)
    with pytest.raises(RuntimeError, match=r"step_4\.pt"):
        train(_smoke(tmp_path, "train.checkpoint_every=2"))


def test_error_without_a_checkpoint_says_none_was_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wrapper = _Wrapper({2: lambda total, ce: (total * float("nan"), ce * float("nan"))})
    _install(monkeypatch, wrapper)
    with pytest.raises(RuntimeError, match="no checkpoint"):
        train(_smoke(tmp_path))


def test_interval_average_is_the_window_mean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wrapper = _Wrapper()
    _install(monkeypatch, wrapper)
    path = train(_smoke(tmp_path))  # smoke: 40 updates, grad_accum 1, eval every 20
    metrics = json.loads(path.read_text(encoding="utf-8"))["metrics"]
    history = metrics["history"]
    assert [h["step"] for h in history] == [0, 20, 40]
    assert wrapper.calls == 40  # call i is update i - 1
    assert history[0]["train_loss_avg"] == history[0]["train_loss"]
    assert history[1]["train_loss_avg"] == pytest.approx(statistics.fmean(wrapper.ce[0:20]))
    assert history[2]["train_loss_avg"] == pytest.approx(statistics.fmean(wrapper.ce[20:40]))
    assert metrics["final_train_loss_avg"] == history[-1]["train_loss_avg"]


def test_interval_average_covers_a_short_last_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wrapper = _Wrapper()
    _install(monkeypatch, wrapper)
    path = train(_smoke(tmp_path, "train.max_steps=7", "train.eval_every=3"))
    history = json.loads(path.read_text(encoding="utf-8"))["metrics"]["history"]
    assert [h["step"] for h in history] == [0, 3, 6, 7]
    assert history[1]["train_loss_avg"] == pytest.approx(statistics.fmean(wrapper.ce[0:3]))
    assert history[2]["train_loss_avg"] == pytest.approx(statistics.fmean(wrapper.ce[3:6]))
    assert history[3]["train_loss_avg"] == pytest.approx(wrapper.ce[6])


def test_interval_average_with_grad_accum_is_the_mean_of_update_means(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wrapper = _Wrapper()
    _install(monkeypatch, wrapper)
    cfg = _smoke(
        tmp_path,
        "train.grad_accum=3",
        "data.batch_size=2",
        "train.max_steps=8",
        "train.eval_every=4",
    )
    metrics = json.loads(train(cfg).read_text(encoding="utf-8"))["metrics"]
    history = metrics["history"]
    assert [h["step"] for h in history] == [0, 4, 8]
    assert wrapper.calls == 24  # 3 micro-batches per update
    updates = [statistics.fmean(wrapper.ce[3 * u : 3 * u + 3]) for u in range(8)]
    assert history[0]["train_loss"] == pytest.approx(updates[0])
    assert history[1]["train_loss"] == pytest.approx(updates[3])
    assert history[1]["train_loss_avg"] == pytest.approx(statistics.fmean(updates[0:4]))
    assert history[2]["train_loss_avg"] == pytest.approx(statistics.fmean(updates[4:8]))
    assert metrics["final_train_loss_avg"] == history[-1]["train_loss_avg"]
