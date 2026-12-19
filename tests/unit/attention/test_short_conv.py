"""Tests for the causal depthwise short convolution with a decode state."""

from __future__ import annotations

import pytest
import torch

from attnlab.attention._short_conv import ShortConv

pytestmark = pytest.mark.unit

B, C, K = 2, 6, 4


def _conv() -> ShortConv:
    torch.manual_seed(0)
    return ShortConv(C, K).double()


def test_short_conv_stepwise_equals_full():
    conv = _conv()
    x = torch.randn(B, 11, C, dtype=torch.float64)
    full, full_state = conv(x, None)
    state = None
    outs = []
    for t in range(x.shape[1]):
        y, state = conv(x[:, t : t + 1], state)
        outs.append(y)
    torch.testing.assert_close(torch.cat(outs, dim=1), full, atol=1e-12, rtol=0)
    torch.testing.assert_close(state, full_state, atol=1e-12, rtol=0)


def test_short_conv_prefill_then_decode_equals_full():
    conv = _conv()
    x = torch.randn(B, 11, C, dtype=torch.float64)
    full, _ = conv(x, None)
    head, state = conv(x[:, :5], None)
    tail, _ = conv(x[:, 5:], state)  # a chunk, not a single step
    torch.testing.assert_close(torch.cat([head, tail], dim=1), full, atol=1e-12, rtol=0)


def test_short_conv_matches_explicit_taps():
    conv = _conv()
    x = torch.randn(B, 7, C, dtype=torch.float64)
    y, _ = conv(x, None)
    w = conv.conv.weight[:, 0]  # [C, K]; tap K-1 multiplies the current token
    padded = torch.cat([torch.zeros(B, K - 1, C, dtype=torch.float64), x], dim=1)
    for t in range(x.shape[1]):
        want = sum(w[:, i] * padded[:, t + i] for i in range(K))
        torch.testing.assert_close(y[:, t], want, atol=1e-12, rtol=0)


def test_short_conv_is_causal_and_state_shape():
    conv = _conv()
    x = torch.randn(B, 9, C, dtype=torch.float64)
    changed = x.clone()
    changed[:, 5:] += 1.0
    y, state = conv(x, None)
    y2, _ = conv(changed, None)
    torch.testing.assert_close(y2[:, :5], y[:, :5], atol=0, rtol=0)
    assert state.shape == (B, C, K - 1)


def test_short_conv_state_when_chunk_shorter_than_tail():
    conv = _conv()
    x = torch.randn(B, 1, C, dtype=torch.float64)
    _, state = conv(x, None)  # one token, K-1 = 3 slots: older slots are zero padding
    assert state.shape == (B, C, K - 1)
    torch.testing.assert_close(state[..., -1], x[:, 0], atol=0, rtol=0)
    assert bool((state[..., :-1] == 0).all())
