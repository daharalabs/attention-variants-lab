"""Tests for Gated DeltaNet (delta rule with a scalar, Mamba2-style decay per head)."""

from __future__ import annotations

import math
from collections.abc import Callable

import pytest
import torch
import torch.nn.functional as F

from attnlab.attention._recurrent import delta_rule_recurrent
from attnlab.attention.base import Mixer
from attnlab.attention.deltanet import DeltaNet
from attnlab.attention.gated_deltanet import GatedDeltaNet
from attnlab.attention.registry import mixer_class

pytestmark = pytest.mark.unit

MakeMixer = Callable[..., Mixer]


def _gdn(make_mixer: MakeMixer, **kwargs) -> GatedDeltaNet:
    mixer = make_mixer("gated_deltanet", **kwargs)
    assert isinstance(mixer, GatedDeltaNet)
    return mixer


def test_gated_deltanet_matches_naive_loop(make_mixer: MakeMixer):
    """Gated DeltaNet eq. 10: ``S_t = S_{t-1} (alpha_t (I - beta k k^T)) + beta v k^T``."""
    mixer = _gdn(make_mixer).double()
    B, T = 2, 9
    H, dk, dv = mixer.n_heads, mixer.d_k, mixer.d_v
    x = torch.randn(B, T, mixer.cfg.d_model, dtype=torch.float64)
    with torch.no_grad():
        y, _ = mixer(x, torch.arange(T))
        q, k, v, beta, log_decay, _ = mixer.project_qkv(x, None)
        assert log_decay is not None and log_decay.shape == (B, H, T)
        q = q * dk**-0.5
        gate = F.silu(mixer.W_g(x)).view(B, T, H, dv)
        heads = torch.zeros(B, T, H, dv, dtype=torch.float64)
        eye = torch.eye(dk, dtype=torch.float64)
        for b in range(B):
            for h in range(H):
                S = torch.zeros(dv, dk, dtype=torch.float64)
                for t in range(T):
                    kt, vt, bt = k[b, h, t], v[b, h, t], beta[b, h, t]
                    alpha = log_decay[b, h, t].exp()
                    S = S @ (alpha * (eye - bt * torch.outer(kt, kt))) + bt * torch.outer(vt, kt)
                    o = S @ q[b, h, t]
                    o = o * torch.rsqrt(o.pow(2).mean() + mixer.out_norm.eps)
                    heads[b, t, h] = gate[b, t, h] * (o * mixer.out_norm.weight)
        want = mixer.W_o(heads.reshape(B, T, H * dv))
    torch.testing.assert_close(y, want, atol=1e-9, rtol=0)


def test_gated_deltanet_alpha_one_equals_deltanet(make_mixer: MakeMixer):
    """With log alpha forced to 0 (A_log -> -inf) the gated model is DeltaNet plus its gate."""
    gdn = _gdn(make_mixer).double()
    plain = make_mixer("deltanet")
    assert isinstance(plain, DeltaNet)
    plain = plain.double()
    plain.load_state_dict(gdn.state_dict(), strict=False)  # the shared projections, convs, norm
    with torch.no_grad():
        gdn.A_log.fill_(-math.inf)
    x = torch.randn(2, 13, 32, dtype=torch.float64)
    positions = torch.arange(13)
    _, _, _, _, log_decay, _ = gdn.project_qkv(x, None)
    assert log_decay is not None and bool((log_decay == 0).all())
    with torch.no_grad():
        got, _ = gdn(x, positions)
        # DeltaNet has no output gate; apply the gate to its normalised heads by hand.
        q, k, v, beta, _, _ = plain.project_qkv(x, None)
        want_heads, _ = delta_rule_recurrent(q * plain.d_k**-0.5, k, v, beta)
        B, T = 2, 13
        heads = plain.out_norm(want_heads).transpose(1, 2).reshape(B, T, -1)
        want = plain.W_o(F.silu(gdn.W_g(x)) * heads)
    torch.testing.assert_close(got, want, atol=1e-9, rtol=0)


def test_decay_init_follows_mamba2(make_mixer: MakeMixer):
    """A = exp(A_log) in [1, 16]; softplus(dt_bias) = dt in [1e-3, 1e-1] (log-uniform)."""
    mixer = _gdn(make_mixer)
    A = mixer.A_log.exp()
    assert bool((A >= 1.0 - 1e-6).all()) and bool((A <= 16.0 + 1e-6).all())
    dt = F.softplus(mixer.dt_bias)
    assert bool((dt >= 1e-3 - 1e-6).all()) and bool((dt <= 1e-1 + 1e-6).all())
    assert mixer.A_log.shape == mixer.dt_bias.shape == (mixer.n_heads,)


def test_decay_is_a_proper_forget_gate(make_mixer: MakeMixer):
    """log alpha = -exp(A_log) softplus(W_a x + dt_bias) < 0, so alpha is in (0, 1)."""
    mixer = _gdn(make_mixer).double()
    x = 3.0 * torch.randn(2, 17, mixer.cfg.d_model, dtype=torch.float64)
    log_alpha = mixer.log_decay(x)
    assert log_alpha.shape == (2, mixer.n_heads, 17)
    assert bool((log_alpha < 0).all())
    z = (mixer.W_a(x) + mixer.dt_bias).transpose(1, 2)
    want = -mixer.A_log.double().exp()[None, :, None] * F.softplus(z)
    torch.testing.assert_close(log_alpha, want, atol=1e-12, rtol=0)


def test_class_attributes_and_rotary_rejected(make_mixer: MakeMixer):
    assert mixer_class("gated_deltanet").accepts == frozenset({"none"})
    assert mixer_class("gated_deltanet").cache_kind == "state"
    with pytest.raises(ValueError, match="rope"):
        make_mixer("gated_deltanet", positional="rope")


def test_chunk_size_does_not_change_output(make_mixer: MakeMixer):
    x = torch.randn(2, 13, 32)
    positions = torch.arange(13)
    with torch.no_grad():
        small, _ = _gdn(make_mixer, chunk_size=2)(x, positions)
        large, _ = _gdn(make_mixer, chunk_size=64)(x, positions)
    torch.testing.assert_close(small, large, atol=1e-5, rtol=1e-4)
