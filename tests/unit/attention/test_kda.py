"""Tests for Kimi Delta Attention (delta rule with a per-key-channel decay)."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch
import torch.nn.functional as F

from attnlab.attention.base import Mixer
from attnlab.attention.gated_deltanet import GatedDeltaNet
from attnlab.attention.kda import KimiDeltaAttention
from attnlab.attention.registry import mixer_class

pytestmark = pytest.mark.unit

MakeMixer = Callable[..., Mixer]


def _kda(make_mixer: MakeMixer, **kwargs) -> KimiDeltaAttention:
    mixer = make_mixer("kda", **kwargs)
    assert isinstance(mixer, KimiDeltaAttention)
    return mixer


def test_kda_matches_naive_loop(make_mixer: MakeMixer):
    """Kimi Linear eq. 1: ``S_t = (I - beta k k^T) Diag(alpha_t) S_{t-1} + beta k v^T``."""
    mixer = _kda(make_mixer).double()
    B, T = 2, 9
    H, dk, dv = mixer.n_heads, mixer.d_k, mixer.d_v
    x = torch.randn(B, T, mixer.cfg.d_model, dtype=torch.float64)
    with torch.no_grad():
        y, _ = mixer(x, torch.arange(T))
        q, k, v, beta, log_decay, _ = mixer.project_qkv(x, None)
        assert log_decay is not None and log_decay.shape == (B, H, T, dk)
        q = q * dk**-0.5
        gate = torch.sigmoid(mixer.W_g_up(mixer.W_g_down(x))).view(B, T, H, dv)
        heads = torch.zeros(B, T, H, dv, dtype=torch.float64)
        eye = torch.eye(dk, dtype=torch.float64)
        for b in range(B):
            for h in range(H):
                S = torch.zeros(dk, dv, dtype=torch.float64)  # [d_k, d_v]
                for t in range(T):
                    kt, vt, bt = k[b, h, t], v[b, h, t], beta[b, h, t]
                    alpha = log_decay[b, h, t].exp()
                    S = (eye - bt * torch.outer(kt, kt)) @ (alpha[:, None] * S)
                    S = S + bt * torch.outer(kt, vt)
                    o = S.T @ q[b, h, t]
                    o = o * torch.rsqrt(o.pow(2).mean() + mixer.out_norm.eps)
                    heads[b, t, h] = gate[b, t, h] * (o * mixer.out_norm.weight)
        want = mixer.W_o(heads.reshape(B, T, H * dv))
    torch.testing.assert_close(y, want, atol=1e-9, rtol=0)


def test_kda_scalar_broadcast_equals_gated_deltanet(
    make_mixer: MakeMixer, monkeypatch: pytest.MonkeyPatch
):
    """A vector decay with equal channels is the scalar decay: same kernel result."""
    kda = _kda(make_mixer).double()
    gdn = make_mixer("gated_deltanet")
    assert isinstance(gdn, GatedDeltaNet)
    gdn = gdn.double()
    own = gdn.state_dict()
    shared = {n: t for n, t in kda.state_dict().items() if n in own and t.shape == own[n].shape}
    gdn.load_state_dict(shared, strict=False)  # projections, convs, norm; not the decay
    x = torch.randn(2, 13, 32, dtype=torch.float64)
    positions = torch.arange(13)
    scalar = torch.rand(2, kda.n_heads, 13, dtype=torch.float64).neg()  # log alpha in (-1, 0)
    vector = scalar[..., None].expand(-1, -1, -1, kda.d_k)
    # Same gate on both sides (none), the decays patched in directly.
    for m in (kda, gdn):
        monkeypatch.setattr(m, "output_gate", lambda x: None)
    monkeypatch.setattr(kda, "log_decay", lambda x: vector)
    monkeypatch.setattr(gdn, "log_decay", lambda x: scalar)
    with torch.no_grad():
        got, _ = kda(x, positions)
        want, _ = gdn(x, positions)
    torch.testing.assert_close(got, want, atol=1e-10, rtol=0)


def test_decay_is_per_key_channel_with_mamba2_init(make_mixer: MakeMixer):
    mixer = _kda(make_mixer).double()
    x = 3.0 * torch.randn(2, 17, mixer.cfg.d_model, dtype=torch.float64)
    with torch.no_grad():
        log_alpha = mixer.log_decay(x)
    assert log_alpha.shape == (2, mixer.n_heads, 17, mixer.d_k)
    assert bool((log_alpha < 0).all())
    # Different key channels of one head decay at different rates.
    assert float(log_alpha[0, 0, 0].std()) > 0
    # Low-rank decay projection, rank = head_dim (Kimi Linear, p. 5).
    assert mixer.W_a_down.out_features == mixer.cfg.head_dim
    A = mixer.A_log.exp()
    assert bool((A >= 1.0 - 1e-6).all()) and bool((A <= 16.0 + 1e-6).all())
    dt = F.softplus(mixer.dt_bias)
    assert bool((dt >= 1e-3 - 1e-6).all()) and bool((dt <= 1e-1 + 1e-6).all())
    assert mixer.A_log.shape == (mixer.n_heads,)
    assert mixer.dt_bias.shape == (mixer.n_heads * mixer.d_k,)


def test_output_gate_is_sigmoid_low_rank(make_mixer: MakeMixer):
    mixer = _kda(make_mixer).double()
    x = torch.randn(2, 5, mixer.cfg.d_model, dtype=torch.float64)
    gate = mixer.output_gate(x)
    assert gate is not None
    assert bool((gate > 0).all()) and bool((gate < 1).all())
    assert mixer.W_g_down.out_features == mixer.cfg.head_dim


def test_decode_with_conv_state_equals_full(make_mixer: MakeMixer):
    mixer = _kda(make_mixer, conv_size=4).double()
    B, T, n_prefill = 2, 9, 3
    x = torch.randn(B, T, mixer.cfg.d_model, dtype=torch.float64)
    with torch.no_grad():
        full, _ = mixer(x, torch.arange(T))
        cache = mixer.init_cache(B, torch.device("cpu"), torch.float64)
        head, cache = mixer(x[:, :n_prefill], torch.arange(n_prefill), cache)
        outs = [head]
        for t in range(n_prefill, T):
            y, cache = mixer(x[:, t : t + 1], torch.tensor([t]), cache)
            outs.append(y)
    torch.testing.assert_close(torch.cat(outs, dim=1), full, atol=1e-9, rtol=0)


def test_class_attributes_and_rotary_rejected(make_mixer: MakeMixer):
    assert mixer_class("kda").accepts == frozenset({"none"})
    assert mixer_class("kda").cache_kind == "state"
    with pytest.raises(ValueError, match="rope"):
        make_mixer("kda", positional="rope")
