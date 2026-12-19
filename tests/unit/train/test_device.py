"""Tests for device and precision resolution."""

from __future__ import annotations

import pytest
import torch

from attnlab.train.device import resolve_device, resolve_precision

pytestmark = pytest.mark.unit


def test_resolve_device_cpu_is_explicit() -> None:
    assert resolve_device("cpu") == torch.device("cpu")


def test_resolve_device_auto_prefers_cuda_then_mps_then_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert resolve_device("auto").type == "cuda"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto").type == "mps"
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert resolve_device("auto").type == "cpu"


def test_resolve_device_unavailable_accelerator_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(ValueError, match="cuda"):
        resolve_device("cuda")
    with pytest.raises(ValueError, match="mps"):
        resolve_device("mps")


def test_resolve_precision_cpu_auto_is_fp32() -> None:
    assert resolve_precision("auto", torch.device("cpu")) is None
    assert resolve_precision("fp32", torch.device("cpu")) is None


def test_resolve_precision_bf16_on_cpu_is_allowed_when_explicit() -> None:
    assert resolve_precision("bf16", torch.device("cpu")) == torch.bfloat16


def test_resolve_precision_auto_on_accelerators(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: True)
    assert resolve_precision("auto", torch.device("cuda")) == torch.bfloat16
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: False)
    assert resolve_precision("auto", torch.device("cuda")) is None
    assert resolve_precision("auto", torch.device("mps")) == torch.bfloat16


def test_resolve_precision_rejects_unknown_names() -> None:
    with pytest.raises(ValueError, match="fp16"):
        resolve_precision("fp16", torch.device("cpu"))
