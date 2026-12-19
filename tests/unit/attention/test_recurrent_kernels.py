"""Tests for the shared recurrent and chunked kernels (gated linear and delta rule)."""

from __future__ import annotations

import functools
from typing import Any

import pytest
import torch

from attnlab.attention._recurrent import (
    delta_rule_chunked,
    delta_rule_recurrent,
    gated_linear_chunked,
    gated_linear_recurrent,
)

pytestmark = pytest.mark.unit

ATOL = 1e-10
B, H, DK, DV = 2, 3, 5, 4


def make_inputs(T, decay, *, dtype=torch.float64, seed=0, strong=False):
    """Random q, k, v, beta and a log-decay of the requested kind (keys unit-norm)."""
    g = torch.Generator().manual_seed(seed)

    def rnd(*shape):
        return torch.randn(*shape, generator=g, dtype=torch.float64)

    q, v = rnd(B, H, T, DK), rnd(B, H, T, DV)
    k = rnd(B, H, T, DK)
    k = k / k.norm(dim=-1, keepdim=True)
    beta = torch.rand(B, H, T, generator=g, dtype=torch.float64)
    scale = 5.0 if strong else 0.6
    if decay is None:
        log_decay = None
    elif decay == "scalar":
        log_decay = -scale * torch.rand(B, H, T, generator=g, dtype=torch.float64)
    else:
        log_decay = -scale * torch.rand(B, H, T, DK, generator=g, dtype=torch.float64)
    return (
        q.to(dtype),
        k.to(dtype),
        v.to(dtype),
        beta.to(dtype),
        (None if log_decay is None else log_decay.to(dtype)),
    )


def naive_quadratic_linear(q, k, v, log_decay):
    """o_i = sum_{j<=i} ((q_i * exp(G_i - G_j)) . k_j) v_j, G the inclusive cumulative log-decay.

    Written as an explicit double loop over positions; it never touches the kernels' state.
    """
    Bq, Hq, T, _ = q.shape
    if log_decay is None:
        log_decay = torch.zeros(Bq, Hq, T, 1, dtype=q.dtype)
    elif log_decay.ndim == 3:
        log_decay = log_decay[..., None]
    G = log_decay.cumsum(dim=2)  # [B, H, T, 1 or dk]
    out = torch.zeros(Bq, Hq, T, v.shape[-1], dtype=q.dtype)
    for i in range(T):
        for j in range(i + 1):
            w = (q[:, :, i] * torch.exp(G[:, :, i] - G[:, :, j]) * k[:, :, j]).sum(-1)
            out[:, :, i] += w[..., None] * v[:, :, j]
    return out


def naive_delta_loop(q, k, v, beta, log_decay):
    """Explicit matrix form S_t = (I - beta k k^T) diag(a) S_{t-1} + beta k v^T, per (b, h, t)."""
    Bq, Hq, T, dk = q.shape
    dv = v.shape[-1]
    if log_decay is None:
        log_decay = torch.zeros(Bq, Hq, T, 1, dtype=q.dtype)
    elif log_decay.ndim == 3:
        log_decay = log_decay[..., None]
    out = torch.zeros(Bq, Hq, T, dv, dtype=q.dtype)
    eye = torch.eye(dk, dtype=q.dtype)
    for b in range(Bq):
        for h in range(Hq):
            S = torch.zeros(dk, dv, dtype=q.dtype)
            for t in range(T):
                a = torch.exp(log_decay[b, h, t]).expand(dk)
                kt = k[b, h, t][:, None]
                S = (eye - beta[b, h, t] * kt @ kt.T) @ (a[:, None] * S)
                S = S + beta[b, h, t] * kt @ v[b, h, t][None, :]
                out[b, h, t] = S.T @ q[b, h, t]
    return out


@pytest.mark.parametrize("decay", [None, "scalar", "vector"])
def test_linear_recurrent_equals_chunked_equals_naive(decay):  # (#9)
    q, k, v, _, ld = make_inputs(11, decay)
    want = naive_quadratic_linear(q, k, v, ld)
    o_rec, s_rec = gated_linear_recurrent(q, k, v, ld)
    o_chk, s_chk = gated_linear_chunked(q, k, v, ld, chunk_size=4)
    torch.testing.assert_close(o_rec, want, atol=ATOL, rtol=0)
    torch.testing.assert_close(o_chk, want, atol=ATOL, rtol=0)
    torch.testing.assert_close(s_chk, s_rec, atol=ATOL, rtol=0)


@pytest.mark.parametrize("decay", [None, "scalar", "vector"])
def test_delta_recurrent_equals_chunked_equals_naive(decay):  # (#9)
    q, k, v, beta, ld = make_inputs(11, decay)
    want = naive_delta_loop(q, k, v, beta, ld)
    o_rec, s_rec = delta_rule_recurrent(q, k, v, beta, ld)
    o_chk, s_chk = delta_rule_chunked(q, k, v, beta, ld, chunk_size=4)
    torch.testing.assert_close(o_rec, want, atol=ATOL, rtol=0)
    torch.testing.assert_close(o_chk, want, atol=ATOL, rtol=0)
    torch.testing.assert_close(s_chk, s_rec, atol=ATOL, rtol=0)


@pytest.mark.parametrize("decay", [None, "scalar", "vector"])
@pytest.mark.parametrize("T,C", [(13, 4), (1, 4), (16, 16), (31, 8)])
def test_chunked_matches_recurrent_odd_lengths(T, C, decay):  # Review Focus 1
    q, k, v, beta, ld = make_inputs(T, decay, seed=T)
    S0 = torch.randn(B, H, DK, DV, dtype=torch.float64)
    o_r, s_r = gated_linear_recurrent(q, k, v, ld, S0)
    o_c, s_c = gated_linear_chunked(q, k, v, ld, S0, chunk_size=C)
    assert o_c.shape == o_r.shape
    torch.testing.assert_close(o_c, o_r, atol=ATOL, rtol=0)
    torch.testing.assert_close(s_c, s_r, atol=ATOL, rtol=0)
    o_r, s_r = delta_rule_recurrent(q, k, v, beta, ld, S0)
    o_c, s_c = delta_rule_chunked(q, k, v, beta, ld, S0, chunk_size=C)
    assert o_c.shape == o_r.shape
    torch.testing.assert_close(o_c, o_r, atol=ATOL, rtol=0)
    torch.testing.assert_close(s_c, s_r, atol=ATOL, rtol=0)


@pytest.mark.parametrize("decay", [None, "scalar", "vector"])
def test_initial_state_continuity(decay):
    """chunked(x[:7]) state -> recurrent(x[7:]) == chunked(x), for outputs and final state."""
    q, k, v, beta, ld = make_inputs(15, decay)
    cut = 7

    def head(t: Any) -> Any:
        return None if t is None else t[:, :, :cut]

    def tail(t: Any) -> Any:
        return None if t is None else t[:, :, cut:]

    full_o, full_s = gated_linear_chunked(q, k, v, ld, chunk_size=4)
    _, s7 = gated_linear_chunked(head(q), head(k), head(v), head(ld), chunk_size=4)
    o_tail, s_end = gated_linear_recurrent(tail(q), tail(k), tail(v), tail(ld), s7)
    torch.testing.assert_close(o_tail, full_o[:, :, cut:], atol=ATOL, rtol=0)
    torch.testing.assert_close(s_end, full_s, atol=ATOL, rtol=0)

    full_o, full_s = delta_rule_chunked(q, k, v, beta, ld, chunk_size=4)
    _, s7 = delta_rule_chunked(head(q), head(k), head(v), head(beta), head(ld), chunk_size=4)
    o_tail, s_end = delta_rule_recurrent(tail(q), tail(k), tail(v), tail(beta), tail(ld), s7)
    torch.testing.assert_close(o_tail, full_o[:, :, cut:], atol=ATOL, rtol=0)
    torch.testing.assert_close(s_end, full_s, atol=ATOL, rtol=0)


@pytest.mark.parametrize(
    "delta",
    [delta_rule_recurrent, functools.partial(delta_rule_chunked, chunk_size=2)],
    ids=["recurrent", "chunked"],
)
def test_delta_rule_corrects_overwritten_association(delta):  # (#9) lesson 6
    """Write v=40 then v=55 under the same key: the delta rule reads 55, additive reads 95."""
    f64 = torch.float64
    k = torch.tensor([[[[1.0, 0.0], [1.0, 0.0], [0.0, 0.0]]]], dtype=f64)  # key A = e1
    v = torch.tensor([[[[40.0], [55.0], [0.0]]]], dtype=f64)
    q = torch.tensor([[[[0.0, 0.0], [0.0, 0.0], [1.0, 0.0]]]], dtype=f64)  # read key A
    beta = torch.tensor([[[1.0, 1.0, 0.0]]], dtype=f64)
    o, _ = delta(q, k, v, beta)
    torch.testing.assert_close(o[0, 0, 2, 0], torch.tensor(55.0, dtype=f64), atol=1e-12, rtol=0)
    for additive in (gated_linear_recurrent, gated_linear_chunked):
        o_add, _ = additive(q, k, v)
        torch.testing.assert_close(
            o_add[0, 0, 2, 0], torch.tensor(95.0, dtype=f64), atol=1e-12, rtol=0
        )


KERNELS = {
    "linear_recurrent": lambda q, k, v, beta, ld: gated_linear_recurrent(q, k, v, ld),
    "linear_chunked": lambda q, k, v, beta, ld: gated_linear_chunked(q, k, v, ld, chunk_size=16),
    "delta_recurrent": lambda q, k, v, beta, ld: delta_rule_recurrent(q, k, v, beta, ld),
    "delta_chunked": lambda q, k, v, beta, ld: delta_rule_chunked(q, k, v, beta, ld, chunk_size=16),
}


@pytest.mark.parametrize("name", list(KERNELS))
@pytest.mark.parametrize("decay", ["scalar", "vector"])
def test_bf16_strong_decay_long_sequence(name, decay):  # Review Focus 3
    """T=256 with log_decay around -5 per step: bf16 stays finite and close to float32."""
    kernel = KERNELS[name]
    q, k, v, beta, ld = make_inputs(256, decay, dtype=torch.bfloat16, strong=True)
    q = q * DK**-0.5  # mixers scale q like this; keeps outputs O(1), so bf16 rounding is < 2e-2
    o16, s16 = kernel(q, k, v, beta, ld)
    assert o16.dtype == torch.bfloat16
    assert torch.isfinite(o16).all()
    assert torch.isfinite(s16).all()
    o32, _ = kernel(q.float(), k.float(), v.float(), beta.float(), ld.float())
    torch.testing.assert_close(o16.float(), o32, atol=2e-2, rtol=0)


@pytest.mark.parametrize("decay", [None, "scalar", "vector"])
def test_float32_inputs_return_input_dtype_float32_state(decay):
    q, k, v, beta, ld = make_inputs(9, decay, dtype=torch.float32)
    for kernel in KERNELS.values():
        o, s = kernel(q, k, v, beta, ld)
        assert o.dtype == torch.float32 and s.dtype == torch.float32
        assert o.shape == (B, H, 9, DV) and s.shape == (B, H, DK, DV)


def _grads(kernel, leaves, names, **kwargs):
    for t in leaves.values():
        t.grad = None
    out, _ = kernel(*[leaves[n] for n in names], **kwargs)
    out.square().sum().backward()
    return [leaves[n].grad.clone() for n in names]


@pytest.mark.parametrize("decay", ["scalar", "vector"])
def test_chunked_gradients_match_recurrent(decay):
    q, k, v, beta, ld = make_inputs(10, decay)
    leaves = {
        n: t.clone().requires_grad_(True)
        for n, t in zip(("q", "k", "v", "beta", "ld"), (q, k, v, beta, ld), strict=True)
    }
    linear = ("q", "k", "v", "ld")
    for g_rec, g_chk in zip(
        _grads(gated_linear_recurrent, leaves, linear),
        _grads(gated_linear_chunked, leaves, linear, chunk_size=4),
        strict=True,
    ):
        torch.testing.assert_close(g_chk, g_rec, atol=1e-8, rtol=0)
    delta = ("q", "k", "v", "beta", "ld")
    for g_rec, g_chk in zip(
        _grads(delta_rule_recurrent, leaves, delta),
        _grads(delta_rule_chunked, leaves, delta, chunk_size=4),
        strict=True,
    ):
        torch.testing.assert_close(g_chk, g_rec, atol=1e-8, rtol=0)


def test_chunk_size_must_be_positive():
    q, k, v, beta, ld = make_inputs(4, "scalar")
    with pytest.raises(ValueError, match="chunk_size"):
        gated_linear_chunked(q, k, v, ld, chunk_size=0)
    with pytest.raises(ValueError, match="chunk_size"):
        delta_rule_chunked(q, k, v, beta, ld, chunk_size=0)
