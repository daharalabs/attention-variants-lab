"""Tests for the mask builder and the reference softmax core."""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch

from attnlab.attention.core import build_mask, softmax_attention

pytestmark = pytest.mark.unit


def naive_attention(q, k, v, allowed, scale, bias=None, sink=None):
    """Independent triple-loop attention (one query row at a time, Python floats for the sum)."""
    B, H, Tq, _ = q.shape
    H_kv, Tk = k.shape[1], k.shape[2]
    group = H // H_kv
    allowed = allowed.expand(B, H, Tq, Tk)
    out = torch.zeros(B, H, Tq, v.shape[-1], dtype=q.dtype)
    for b in range(B):
        for h in range(H):
            hk = h // group
            for i in range(Tq):
                keys = [j for j in range(Tk) if bool(allowed[b, h, i, j])]
                if not keys:
                    continue
                logits = []
                for j in keys:
                    z = float((q[b, h, i] * k[b, hk, j]).sum()) * scale
                    if bias is not None:
                        z += float(bias.expand(B, H, Tq, Tk)[b, h, i, j])
                    logits.append(z)
                denom = sum(math.exp(z) for z in logits)
                if sink is not None:
                    denom += math.exp(float(sink[h]))
                for z, j in zip(logits, keys, strict=True):
                    out[b, h, i] += (math.exp(z) / denom) * v[b, hk, j]
    return out


def _qkv(B=2, H=4, H_kv=2, T=7, d=8, dtype=torch.float64, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(B, H, T, d, generator=g, dtype=dtype)
    k = torch.randn(B, H_kv, T, d, generator=g, dtype=dtype)
    v = torch.randn(B, H_kv, T, d, generator=g, dtype=dtype)
    return q, k, v


def test_build_mask_causal_window_sink():
    q = torch.arange(6)
    m = build_mask(q, q, window=2, n_sink=1)
    assert m[5].tolist() == [True, False, False, False, True, True]
    assert not m[0, 1]  # causal


def test_build_mask_plain_causal_and_shape():
    q = torch.arange(3, 6)
    k = torch.arange(6)
    m = build_mask(q, k)
    assert m.shape == (3, 6)
    assert m.dtype == torch.bool
    assert m[0].tolist() == [True, True, True, True, False, False]


def test_softmax_attention_matches_naive_gqa():
    q, k, v = _qkv()
    pos = torch.arange(7)
    mask = build_mask(pos, pos)
    out = softmax_attention(q, k, v, mask=mask)
    ref = naive_attention(q, k, v, mask, scale=8**-0.5)
    torch.testing.assert_close(out, ref, atol=1e-12, rtol=0)


def test_bias_added_after_scaling():
    q, k, v = _qkv(H_kv=4)
    pos = torch.arange(7)
    mask = build_mask(pos, pos)
    bias = torch.randn(1, 4, 7, 7, dtype=torch.float64)
    out = softmax_attention(q, k, v, mask=mask, bias=bias, scale=0.3)
    ref = naive_attention(q, k, v, mask, scale=0.3, bias=bias)
    torch.testing.assert_close(out, ref, atol=1e-12, rtol=0)


def test_return_weights_rows_sum_to_one():
    q, k, v = _qkv()
    pos = torch.arange(7)
    out, w = softmax_attention(q, k, v, mask=build_mask(pos, pos), return_weights=True)
    assert w.shape == (2, 4, 7, 7)
    torch.testing.assert_close(w.sum(-1), torch.ones(2, 4, 7, dtype=torch.float64))
    assert out.shape == q.shape


def test_sink_logit_matches_formula():
    # a_ij = e^z_ij / (e^b_h + sum_k e^z_ik)
    q, k, v = _qkv(H_kv=4)
    pos = torch.arange(7)
    mask = build_mask(pos, pos)
    sink = torch.tensor([0.5, -1.0, 2.0, 0.0], dtype=torch.float64)
    out, w = softmax_attention(q, k, v, mask=mask, sink_logit=sink, return_weights=True)
    ref = naive_attention(q, k, v, mask, scale=8**-0.5, sink=sink)
    torch.testing.assert_close(out, ref, atol=1e-12, rtol=0)
    # the sink absorbs mass, so rows sum to strictly less than one
    assert bool((w.sum(-1) < 1).all())


def test_sink_logit_very_negative_equals_no_sink():
    q, k, v = _qkv()
    pos = torch.arange(7)
    mask = build_mask(pos, pos)
    sink = torch.full((4,), -1e4, dtype=torch.float64)
    with_sink = softmax_attention(q, k, v, mask=mask, sink_logit=sink)
    without = softmax_attention(q, k, v, mask=mask)
    torch.testing.assert_close(with_sink, without, atol=1e-12, rtol=0)


def test_fully_masked_row_is_zero():
    q, k, v = _qkv()
    q = q.clone().requires_grad_(True)
    k = k.clone().requires_grad_(True)
    v = v.clone().requires_grad_(True)
    pos = torch.arange(7)
    mask = build_mask(pos, pos).clone()
    mask[3] = False
    out = softmax_attention(q, k, v, mask=mask)
    assert torch.equal(out[:, :, 3], torch.zeros_like(out[:, :, 3]))
    assert torch.isfinite(out).all()
    out.sum().backward()
    for t in (q, k, v):
        assert t.grad is not None and torch.isfinite(t.grad).all()


def test_sdpa_fully_masked_row_is_zero_with_finite_gradients():
    # Checked on CPU; CUDA behaviour is not verified (the GPU equivalence work is tracked in #29).
    q, k, v = _qkv(dtype=torch.float32)
    q, k, v = (t.clone().requires_grad_(True) for t in (q, k, v))
    pos = torch.arange(7)
    mask = build_mask(pos, pos).clone()
    mask[3] = False
    out = softmax_attention(q, k, v, mask=mask, impl="sdpa")
    assert torch.equal(out[:, :, 3], torch.zeros_like(out[:, :, 3]))
    assert torch.isfinite(out).all()
    out.sum().backward()
    for t in (q, k, v):
        assert t.grad is not None and torch.isfinite(t.grad).all()


def test_fully_masked_row_with_sink_is_zero():
    q, k, v = _qkv(H_kv=4)
    mask = torch.zeros(7, 7, dtype=torch.bool)
    sink = torch.zeros(4, dtype=torch.float64)
    out = softmax_attention(q, k, v, mask=mask, sink_logit=sink)
    assert torch.equal(out, torch.zeros_like(out))


@pytest.mark.parametrize("batched", [False, True])
def test_softmax_attention_per_head_mask(batched):
    q, k, v = _qkv()
    g = torch.Generator().manual_seed(1)
    shape = (2, 4, 7, 7) if batched else (4, 7, 7)
    mask = torch.rand(*shape, generator=g) > 0.4
    out = softmax_attention(q, k, v, mask=mask)
    ref = naive_attention(q, k, v, mask, scale=8**-0.5)
    torch.testing.assert_close(out, ref, atol=1e-12, rtol=0)


def test_sdpa_impl_matches_reference():
    q, k, v = _qkv(dtype=torch.float32)
    pos = torch.arange(7)
    mask = build_mask(pos, pos)
    ref = softmax_attention(q, k, v, mask=mask, impl="reference")
    fast = softmax_attention(q, k, v, mask=mask, impl="sdpa")
    torch.testing.assert_close(fast, ref, atol=1e-5, rtol=0)


@pytest.mark.parametrize("option", ["bias", "sink_logit", "return_weights"])
def test_sdpa_rejects_unsupported_options(option):
    q, k, v = _qkv(H_kv=4, dtype=torch.float32)
    pos = torch.arange(7)
    options: dict[str, dict[str, Any]] = {
        "bias": {"bias": torch.zeros(1, 1, 7, 7)},
        "sink_logit": {"sink_logit": torch.zeros(4)},
        "return_weights": {"return_weights": True},
    }
    extra = options[option]
    with pytest.raises(ValueError, match="sdpa"):
        softmax_attention(q, k, v, mask=build_mask(pos, pos), impl="sdpa", **extra)


def test_reference_runs_under_bf16_autocast():
    """Autocast makes matmuls bf16; the reference must still mask and softmax in float32."""
    q, k, v = _qkv(dtype=torch.float32)
    pos = torch.arange(7)
    mask = build_mask(pos, pos)
    expected = softmax_attention(q, k, v, mask=mask)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out = softmax_attention(q, k, v, mask=mask)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, expected, atol=1e-5, rtol=0)
