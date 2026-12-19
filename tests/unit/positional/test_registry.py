"""Tests for the positional scheme base class and registry."""

from __future__ import annotations

import pytest
import torch

from attnlab.positional import registry
from attnlab.positional.base import NoPE, PositionalScheme
from attnlab.positional.registry import build_positional, positional_names, register_positional

pytestmark = pytest.mark.unit

DIMS = {"d_model": 32, "n_heads": 4, "head_dim": 8, "max_seq_len": 64}


def test_nope_is_identity():
    nope = build_positional("nope", **DIMS)
    assert isinstance(nope, NoPE) and nope.kind == "none"
    x = torch.randn(2, 4, 5, 8)
    pos = torch.arange(5)
    assert nope.rotate(x, pos) is x
    assert nope.rotate(x, pos, inverse=True) is x
    assert nope.embed(pos) is None
    assert nope.score_bias(x, pos, pos) is None
    assert nope.value_term(x, pos, pos) is None


def test_scheme_defaults():
    assert PositionalScheme.per_layer is False
    assert PositionalScheme.exact_cached_decode is True
    assert NoPE(**DIMS).embedding_scale == 1.0
    assert "nope" in positional_names()


def test_unknown_name_lists_known():
    with pytest.raises(KeyError, match="nope"):
        build_positional("does-not-exist", **DIMS)


def test_duplicate_registration_raises(monkeypatch):
    monkeypatch.setattr(registry, "_POSITIONALS", {})
    register_positional("x")(NoPE)
    with pytest.raises(ValueError, match="x"):
        register_positional("x")(NoPE)


def test_build_positional_passes_kwargs(monkeypatch):
    monkeypatch.setattr(registry, "_POSITIONALS", {})

    @register_positional("k")
    class K(NoPE):
        def __init__(self, *, theta: float = 1.0, **dims):
            super().__init__(**dims)
            self.theta = theta

    s = build_positional("k", theta=3.0, **DIMS)
    assert isinstance(s, K) and s.theta == 3.0
    assert positional_names() == ["k"]
