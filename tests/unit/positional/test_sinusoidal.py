"""Tests for the sinusoidal absolute position encoding."""

from __future__ import annotations

import math

import pytest
import torch

from attnlab.positional.registry import build_positional
from attnlab.positional.sinusoidal import Sinusoidal

pytestmark = pytest.mark.unit

DIMS: dict[str, int] = {"d_model": 32, "n_heads": 4, "head_dim": 8, "max_seq_len": 64}


def _sinusoidal(**overrides: int) -> Sinusoidal:
    scheme = build_positional("sinusoidal", **{**DIMS, **overrides})
    assert isinstance(scheme, Sinusoidal)
    return scheme


def _closed_form(positions: list[int], d_model: int) -> torch.Tensor:
    """PE(p, 2i) = sin(p / 10000^(2i/d)), PE(p, 2i+1) = cos(...), written as a naive loop."""
    out = torch.empty(len(positions), d_model, dtype=torch.float64)
    for row, p in enumerate(positions):
        for i in range(d_model // 2):
            angle = p / 10000 ** (2 * i / d_model)
            out[row, 2 * i] = math.sin(angle)
            out[row, 2 * i + 1] = math.cos(angle)
    return out


def test_sinusoidal_rejects_negative_positions():
    with pytest.raises(ValueError, match="negative"):
        _sinusoidal().embed(torch.tensor([-1, 0]))


def test_sinusoidal_is_registered_as_additive():
    scheme = _sinusoidal()
    assert scheme.name == "sinusoidal" and scheme.kind == "additive"
    assert scheme.pe.shape == (64, 32) and scheme.pe.dtype == torch.float32
    assert list(scheme.parameters()) == []  # nothing is learned


def test_sinusoidal_matches_closed_form():
    scheme = _sinusoidal()
    positions = torch.arange(64)
    got = scheme.embed(positions)
    assert got.shape == (64, 32) and got.dtype == torch.float32
    torch.testing.assert_close(got.double(), _closed_form(list(range(64)), 32), atol=1e-6, rtol=0)


def test_sinusoidal_embed_selects_rows_by_position():
    scheme = _sinusoidal()
    positions = torch.tensor([5, 0, 63, 5])
    torch.testing.assert_close(scheme.embed(positions), scheme.pe[positions])


def test_sinusoidal_beyond_table_matches_formula():
    scheme = _sinusoidal(max_seq_len=16)
    positions = torch.tensor([3, 15, 16, 40, 5000])  # mixes in-table and beyond-table rows
    got = scheme.embed(positions)
    torch.testing.assert_close(
        got.double(), _closed_form([3, 15, 16, 40, 5000], 32), atol=1e-6, rtol=0
    )
    # rows inside the table are identical whether or not the call also asks past it
    torch.testing.assert_close(got[:2], scheme.pe[[3, 15]])


def test_sinusoidal_embedding_scale_is_sqrt_d():
    assert _sinusoidal().embedding_scale == math.sqrt(32)
    assert _sinusoidal(d_model=64, head_dim=16).embedding_scale == 8.0


def test_sinusoidal_needs_even_d_model():
    with pytest.raises(ValueError, match="even"):
        _sinusoidal(d_model=31)
