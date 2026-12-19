"""Regression: the seeded RNG streams that every experiment depends on stay pinned.

If one of these fails after a dependency bump, results from earlier runs are no longer
reproducible and the change must be called out in the changelog.
"""

from __future__ import annotations

import random

import numpy as np
import pytest
import torch

from attnlab.utils import set_seed


@pytest.mark.regression
def test_seed_zero_streams_are_pinned() -> None:
    set_seed(0)
    assert random.random() == pytest.approx(0.8444218515250481, abs=1e-12)
    assert float(np.random.rand()) == pytest.approx(0.5488135039273248, abs=1e-12)  # noqa: NPY002
    assert torch.rand(1).item() == pytest.approx(0.4962565898895264, abs=1e-6)
