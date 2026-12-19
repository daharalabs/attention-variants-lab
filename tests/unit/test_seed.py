"""Unit tests for ``attnlab.utils.seed.set_seed``."""

from __future__ import annotations

import random
from collections.abc import Iterator

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from attnlab.utils import set_seed
from attnlab.utils.seed import MAX_SEED


def _draw() -> tuple[float, float, list[float]]:
    return (
        random.random(),
        float(np.random.rand()),  # noqa: NPY002 - exercising the legacy global generator
        torch.rand(4).tolist(),
    )


@pytest.fixture
def restore_determinism() -> Iterator[None]:
    """Undo global determinism flags so tests do not leak state."""
    prev_algos = torch.are_deterministic_algorithms_enabled()
    prev_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    prev_det = torch.backends.cudnn.deterministic
    prev_bench = torch.backends.cudnn.benchmark
    yield
    torch.use_deterministic_algorithms(prev_algos, warn_only=prev_warn)
    torch.backends.cudnn.deterministic = prev_det
    torch.backends.cudnn.benchmark = prev_bench


@pytest.mark.unit
def test_same_seed_reproduces_all_generators() -> None:
    set_seed(123)
    first = _draw()
    set_seed(123)
    second = _draw()
    assert first == second


@pytest.mark.unit
def test_different_seeds_differ() -> None:
    set_seed(1)
    first = _draw()
    set_seed(2)
    second = _draw()
    assert first != second


@pytest.mark.unit
def test_seed_zero_is_valid() -> None:
    set_seed(0)
    first = torch.rand(3)
    set_seed(0)
    assert torch.equal(first, torch.rand(3))


@pytest.mark.unit
def test_max_seed_is_valid() -> None:
    set_seed(MAX_SEED)


@pytest.mark.unit
@pytest.mark.parametrize("bad", [-1, MAX_SEED + 1])
def test_out_of_range_seed_raises(bad: int) -> None:
    with pytest.raises(ValueError, match="seed must be in"):
        set_seed(bad)


@pytest.mark.unit
@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.uint32, np.uint64])
def test_numpy_integer_seed_matches_python_int(dtype: type) -> None:
    set_seed(42)
    expected = _draw()
    set_seed(dtype(42))
    assert _draw() == expected


@pytest.mark.unit
@pytest.mark.parametrize("bad", [np.int64(-1), np.int64(MAX_SEED + 1)])
def test_out_of_range_numpy_seed_raises(bad: object) -> None:
    with pytest.raises(ValueError, match="seed must be in"):
        set_seed(bad)  # type: ignore[arg-type]


@pytest.mark.unit
@pytest.mark.parametrize("bad", [1.5, np.float64(3.0), "7", None, True, np.bool_(True)])
def test_non_int_seed_raises(bad: object) -> None:
    with pytest.raises(TypeError, match="seed must be an int"):
        set_seed(bad)  # type: ignore[arg-type]


@pytest.mark.unit
def test_sets_pythonhashseed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    set_seed(99)
    import os

    assert os.environ["PYTHONHASHSEED"] == "99"
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)


@pytest.mark.unit
def test_deterministic_flag_enables_torch_determinism(
    restore_determinism: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    set_seed(5, deterministic=True)
    assert torch.are_deterministic_algorithms_enabled()
    assert torch.backends.cudnn.deterministic is True
    assert torch.backends.cudnn.benchmark is False


@pytest.mark.unit
def test_default_does_not_touch_determinism(restore_determinism: None) -> None:
    torch.use_deterministic_algorithms(False)
    set_seed(5)
    assert not torch.are_deterministic_algorithms_enabled()


@pytest.mark.unit
@settings(max_examples=25, deadline=None)
@given(seed=st.integers(min_value=0, max_value=MAX_SEED))
def test_reproducible_for_any_valid_seed(seed: int) -> None:
    set_seed(seed)
    first = _draw()
    set_seed(seed)
    assert first == _draw()
