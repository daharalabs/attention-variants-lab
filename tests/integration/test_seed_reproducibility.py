"""Integration: two seeded mini training runs produce bit-identical weights."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from attnlab.utils import set_seed


def _train_tiny(seed: int, steps: int = 5) -> dict[str, torch.Tensor]:
    set_seed(seed)
    model = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 1))
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    x = torch.randn(32, 8)
    y = torch.randn(32, 1)
    for _ in range(steps):
        opt.zero_grad()
        loss = nn.functional.mse_loss(model(x), y)
        loss.backward()
        opt.step()
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


@pytest.mark.integration
def test_same_seed_gives_identical_trained_weights() -> None:
    a = _train_tiny(seed=7)
    b = _train_tiny(seed=7)
    assert a.keys() == b.keys()
    for name in a:
        assert torch.equal(a[name], b[name]), name


@pytest.mark.integration
def test_different_seed_gives_different_weights() -> None:
    a = _train_tiny(seed=7)
    b = _train_tiny(seed=8)
    assert any(not torch.equal(a[name], b[name]) for name in a)
