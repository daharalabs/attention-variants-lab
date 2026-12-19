"""Shared pytest configuration."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
import torch

import attnlab.attention
import attnlab.positional  # noqa: F401  (imports every scheme module, which registers it)
from _kwargs import MIXER_TEST_KWARGS, POSITIONAL_TEST_KWARGS, positional_for
from attnlab.attention.base import Mixer, MixerConfig
from attnlab.attention.registry import build_mixer, mixer_class, mixer_names
from attnlab.positional.registry import build_positional, positional_names

__all__ = ["MIXER_TEST_KWARGS", "POSITIONAL_TEST_KWARGS", "positional_for"]  # re-exported for tests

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


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """Parametrise tests over the registries.

    A test taking ``mixer_name`` runs once per registered mixer; one taking ``positional_name``
    runs once per registered positional scheme. This is the only such hook: a second
    definition would silently replace this one.
    """
    if "mixer_name" in metafunc.fixturenames:
        metafunc.parametrize("mixer_name", mixer_names())
    if "positional_name" in metafunc.fixturenames:
        metafunc.parametrize("positional_name", positional_names())


@pytest.fixture
def tiny_mixer_cfg() -> MixerConfig:
    """Tiny shapes shared by the contract tests (``head_dim * n_heads == d_model``)."""
    return MixerConfig(d_model=32, n_heads=4, n_kv_heads=2, head_dim=8, n_layers=2, max_seq_len=64)


@pytest.fixture
def make_mixer(tiny_mixer_cfg: MixerConfig) -> Callable[..., Mixer]:
    """Factory ``make(name, positional=None, **kwargs)`` building a seeded tiny mixer.

    ``positional`` defaults to :func:`positional_for`; ``kwargs`` override the mixer's entry
    in ``MIXER_TEST_KWARGS``.
    """

    def make(name: str, positional: str | None = None, **kwargs: Any) -> Mixer:
        torch.manual_seed(0)
        cfg = tiny_mixer_cfg
        scheme = positional or positional_for(mixer_class(name))
        pos = build_positional(
            scheme,
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            head_dim=cfg.head_dim,
            max_seq_len=cfg.max_seq_len,
        )
        return build_mixer(name, cfg, pos, 0, **{**MIXER_TEST_KWARGS[name], **kwargs})

    return make
