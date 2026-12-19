"""Tests for gated linear attention (GLA)."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch
import torch.nn.functional as F

from attnlab.attention.base import Mixer
from attnlab.attention.cache import RecurrentState
from attnlab.attention.gla import GLA
from attnlab.attention.registry import mixer_class

pytestmark = pytest.mark.unit

MakeMixer = Callable[..., Mixer]


def _gla(make_mixer: MakeMixer, **kwargs) -> GLA:
    mixer = make_mixer("gla", **kwargs)
    assert isinstance(mixer, GLA)
    return mixer


def test_gla_matches_naive_recurrence(make_mixer: MakeMixer):
    """Explicit per-head loop with the module's own weights; float64."""
    mixer = _gla(make_mixer).double()
    B, T = 2, 9
    H, dk, dv = mixer.n_heads, mixer.d_k, mixer.d_v
    x = torch.randn(B, T, mixer.cfg.d_model, dtype=torch.float64)
    with torch.no_grad():
        y, _ = mixer(x, torch.arange(T))
        q = mixer.W_q(x).view(B, T, H, dk) * dk**-0.5
        k = mixer.W_k(x).view(B, T, H, dk)
        v = mixer.W_v(x).view(B, T, H, dv)
        gate = F.silu(mixer.W_r(x)).view(B, T, H, dv)
        z = mixer.W_alpha2(mixer.W_alpha1(x))  # includes the bias b_alpha
        alpha = (F.logsigmoid(z) / mixer.tau).exp().view(B, T, H, dk)
        heads = torch.zeros(B, T, H, dv, dtype=torch.float64)
        for b in range(B):
            for h in range(H):
                S = torch.zeros(dk, dv, dtype=torch.float64)
                for t in range(T):
                    S = alpha[b, t, h][:, None] * S + k[b, t, h][:, None] * v[b, t, h][None, :]
                    o = S.T @ q[b, t, h]
                    o = o * torch.rsqrt(o.pow(2).mean() + mixer.out_norm.eps)
                    heads[b, t, h] = gate[b, t, h] * (o * mixer.out_norm.weight)
        want = mixer.W_o(heads.reshape(B, T, H * dv))
    torch.testing.assert_close(y, want, atol=1e-9, rtol=0)


def test_gla_decay_in_unit_interval(make_mixer: MakeMixer):
    mixer = _gla(make_mixer).double()
    B, T = 2, 17
    x = 3.0 * torch.randn(B, T, mixer.cfg.d_model, dtype=torch.float64)
    log_alpha = mixer.log_decay(x)
    assert log_alpha.shape == (B, mixer.n_heads, T, mixer.d_k)
    alpha = log_alpha.exp()
    assert bool((alpha > 0).all()) and bool((alpha < 1).all())
    # alpha = sigmoid(z)^(1/tau): the 1/tau power pulls every gate towards 1 (slower forgetting)
    z = mixer.W_alpha2(mixer.W_alpha1(x)).view(B, T, mixer.n_heads, mixer.d_k).transpose(1, 2)
    torch.testing.assert_close(alpha, torch.sigmoid(z) ** (1 / mixer.tau), atol=1e-12, rtol=0)
    assert bool((alpha >= torch.sigmoid(z)).all())


def test_gla_dimensions_follow_the_paper(make_mixer: MakeMixer):
    mixer = _gla(make_mixer)
    assert (mixer.d_k, mixer.d_v) == (mixer.cfg.head_dim // 2, mixer.cfg.head_dim)
    assert mixer.W_alpha1.out_features == 16 and mixer.tau == 16
    assert mixer_class("gla").accepts == frozenset({"none"})
    assert mixer_class("gla").cache_kind == "state"


def test_gla_rejects_rotary(make_mixer: MakeMixer):
    with pytest.raises(ValueError, match="rope"):
        make_mixer("gla", positional="rope")


def test_gla_chunk_size_does_not_change_output(make_mixer: MakeMixer):
    x = torch.randn(2, 13, 32)
    positions = torch.arange(13)
    with torch.no_grad():
        small, _ = _gla(make_mixer, chunk_size=2)(x, positions)
        large, _ = _gla(make_mixer, chunk_size=64)(x, positions)
    torch.testing.assert_close(small, large, atol=1e-5, rtol=1e-4)


def test_gla_odd_head_dim_raises():
    from attnlab.attention.base import MixerConfig
    from attnlab.attention.registry import build_mixer
    from attnlab.positional.registry import build_positional

    cfg = MixerConfig(d_model=15, n_heads=3, n_kv_heads=3, head_dim=5, n_layers=1, max_seq_len=8)
    pos = build_positional("nope", d_model=15, n_heads=3, head_dim=5, max_seq_len=8)
    with pytest.raises(ValueError, match="head_dim"):
        build_mixer("gla", cfg, pos, 0)


def test_state_bytes_constant_in_T(make_mixer: MakeMixer):
    mixer = _gla(make_mixer)
    x = torch.randn(2, 13, 32)
    cache = mixer.init_cache(2, torch.device("cpu"), torch.float32)
    assert isinstance(cache, RecurrentState)
    with torch.no_grad():
        _, cache = mixer(x[:, :5], torch.arange(5), cache)
        assert cache is not None
        after_5 = cache.nbytes()
        for t in range(5, 13):
            _, cache = mixer(x[:, t : t + 1], torch.tensor([t]), cache)
        assert cache is not None
        assert cache.nbytes() == after_5
    assert after_5 == 4 * 2 * mixer.n_heads * mixer.d_k * mixer.d_v
