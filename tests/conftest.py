"""Shared pytest configuration."""

from __future__ import annotations

import pytest
import torch

TIER_MARKERS = ("unit", "integration", "regression")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Enforce a tier marker on every test and skip ``gpu`` tests without CUDA.

    Tiers are selected by marker (``make test-unit`` runs ``pytest -m unit``), so an unmarked
    test would silently drop out of every tier. Fail collection instead.
    """
    # get_closest_marker, not item.keywords: keywords also contain directory names such as "unit".
    unmarked = [
        item.nodeid for item in items if not any(item.get_closest_marker(m) for m in TIER_MARKERS)
    ]
    if unmarked:
        raise pytest.UsageError(
            f"tests must carry one of the markers {TIER_MARKERS}: " + ", ".join(unmarked)
        )

    if torch.cuda.is_available():
        return
    skip_gpu = pytest.mark.skip(reason="requires a CUDA device")
    for item in items:
        if item.get_closest_marker("gpu"):
            item.add_marker(skip_gpu)
