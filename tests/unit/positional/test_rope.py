"""Tests for rotary position embedding."""

from __future__ import annotations

import math

import pytest
import torch

from attnlab.positional.registry import build_positional
from attnlab.positional.rope import RoPE

pytestmark = pytest.mark.unit

DIMS: dict[str, int] = {"d_model": 32, "n_heads": 4, "head_dim": 8, "max_seq_len": 64}


def _rope(base: float = 10000.0) -> RoPE:
    scheme = build_positional("rope", **DIMS, base=base)
    assert isinstance(scheme, RoPE)
    return scheme


def test_rope_is_registered_as_rotary():
    rope = _rope()
    assert rope.name == "rope" and rope.kind == "rotary" and rope.base == 10000.0


def test_rope_matches_closed_form():
    # Pair (2i, 2i+1) at position m is rotated by m * base ** (-2i / d); written as a naive loop.
    d, base = 8, 10000.0
    x = torch.randn(2, 3, 5, d, dtype=torch.float64)
    positions = torch.tensor([0, 1, 2, 7, 30])
    got = _rope().rotate(x, positions)
    want = torch.empty_like(x)
    for t, m in enumerate(positions.tolist()):
        for i in range(d // 2):
            angle = m * base ** (-2 * i / d)
            c, s = math.cos(angle), math.sin(angle)
            a, b = x[..., t, 2 * i], x[..., t, 2 * i + 1]
            want[..., t, 2 * i] = a * c - b * s
            want[..., t, 2 * i + 1] = a * s + b * c
    torch.testing.assert_close(got, want, atol=1e-12, rtol=0)


def test_rope_custom_base_changes_frequencies():
    freqs = _rope(base=100.0).inv_freq(8, torch.device("cpu"))
    torch.testing.assert_close(freqs, 100.0 ** (-torch.arange(0, 8, 2) / 8))


def test_rope_inv_freq_dtype():
    f64 = _rope().inv_freq(8, torch.device("cpu"), torch.float64)
    assert f64.dtype == torch.float64
    assert _rope().inv_freq(8, torch.device("cpu")).dtype == torch.float32


def test_rope_relative_shift_invariance():
    # <R_m q, R_n k> depends only on m - n: shifting both positions leaves the logit unchanged.
    rope = _rope()
    q = torch.randn(1, 1, 1, 8, dtype=torch.float64)
    k = torch.randn(1, 1, 1, 8, dtype=torch.float64)
    m, n = torch.tensor([9]), torch.tensor([4])
    base_logit = (rope.rotate(q, m) * rope.rotate(k, n)).sum()
    for s in (1, 7, 100):
        shifted = (rope.rotate(q, m + s) * rope.rotate(k, n + s)).sum()
        torch.testing.assert_close(shifted, base_logit, atol=1e-10, rtol=0)


def test_rope_preserves_norm():
    x = torch.randn(2, 4, 16, 8, dtype=torch.float64)
    y = _rope().rotate(x, torch.arange(16) * 5)
    torch.testing.assert_close(y.norm(dim=-1), x.norm(dim=-1), atol=1e-12, rtol=0)


def test_rope_inverse_undoes_rotation():
    x = torch.randn(2, 4, 16, 8)
    rope = _rope()
    positions = torch.arange(16) * 3
    back = rope.rotate(rope.rotate(x, positions), positions, inverse=True)
    torch.testing.assert_close(back, x, atol=1e-5, rtol=0)


def test_rope_position_zero_is_identity():
    x = torch.randn(1, 2, 1, 8)
    torch.testing.assert_close(_rope().rotate(x, torch.tensor([0])), x)


def test_rope_rejects_odd_head_dim():
    with pytest.raises(ValueError, match="even"):
        _rope().rotate(torch.randn(1, 1, 2, 7), torch.arange(2))


def test_rope_bf16_computes_tables_in_fp32():
    # If the angle tables were built in bf16, positions in the thousands would be badly off.
    # Compare against a float64 rotation of the same (bf16-rounded) inputs; the only error left
    # is rounding the bf16 output.
    positions = torch.arange(0, 4096, 128)
    x = (torch.rand(1, 2, positions.numel(), 8) * 2 - 1).to(torch.bfloat16)
    rope = _rope()
    got = rope.rotate(x, positions)
    assert got.dtype == torch.bfloat16
    want = rope.rotate(x.double(), positions)
    assert (got.double() - want).abs().max() <= 1e-2
    # Same values as rotating in fp32 and casting back.
    torch.testing.assert_close(got, rope.rotate(x.float(), positions).to(torch.bfloat16))
