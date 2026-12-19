"""Tests for linear attention with the elu(x) + 1 feature map."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch
import torch.nn.functional as F

from attnlab.attention.base import Mixer
from attnlab.attention.cache import RecurrentState
from attnlab.attention.linear import LinearAttention
from attnlab.attention.registry import mixer_class

pytestmark = pytest.mark.unit

MakeMixer = Callable[..., Mixer]


def _phi(x: torch.Tensor) -> torch.Tensor:
    return F.elu(x) + 1.0


def _linear(make_mixer: MakeMixer, **kwargs) -> LinearAttention:
    mixer = make_mixer("linear", **kwargs)
    assert isinstance(mixer, LinearAttention)
    return mixer


def test_linear_matches_naive_normalised_formula(make_mixer: MakeMixer):
    """V'_i = phi(q_i)^T sum_{j<=i} phi(k_j) v_j^T / phi(q_i)^T sum_{j<=i} phi(k_j)."""
    mixer = _linear(make_mixer).double()
    B, T = 2, 9
    H, d = mixer.cfg.n_heads, mixer.cfg.head_dim
    x = torch.randn(B, T, mixer.cfg.d_model, dtype=torch.float64)
    with torch.no_grad():
        y, _ = mixer(x, torch.arange(T))
        q = mixer.W_q(x).view(B, T, H, d)
        k = mixer.W_k(x).view(B, T, H, d)
        v = mixer.W_v(x).view(B, T, H, d)
        heads = torch.zeros(B, T, H, d, dtype=torch.float64)
        for i in range(T):
            for b in range(B):
                for h in range(H):
                    num = torch.zeros(d, dtype=torch.float64)
                    den = torch.zeros((), dtype=torch.float64)
                    for j in range(i + 1):
                        w = _phi(q[b, i, h]) @ _phi(k[b, j, h])  # phi(q_i)^T phi(k_j)
                        num += w * v[b, j, h]
                        den += w
                    heads[b, i, h] = num / (den + 1e-6)
        want = mixer.W_o(heads.reshape(B, T, H * d))
    torch.testing.assert_close(y, want, atol=1e-9, rtol=0)


def test_linear_rejects_rotary(make_mixer: MakeMixer):
    with pytest.raises(ValueError, match="rope"):
        make_mixer("linear", positional="rope")


def test_linear_accepts_only_no_positional_scheme():
    assert mixer_class("linear").accepts == frozenset({"none"})
    assert mixer_class("linear").cache_kind == "state"


def test_linear_chunk_size_does_not_change_output(make_mixer: MakeMixer):
    x = torch.randn(2, 13, 32)
    positions = torch.arange(13)
    with torch.no_grad():
        small, _ = make_mixer("linear", chunk_size=2)(x, positions)
        large, _ = make_mixer("linear", chunk_size=64)(x, positions)
    torch.testing.assert_close(small, large, atol=1e-5, rtol=1e-4)


def test_linear_cache_splits_state_and_norm(make_mixer: MakeMixer):
    mixer = _linear(make_mixer)
    cache = mixer.init_cache(2, torch.device("cpu"), torch.bfloat16)
    assert isinstance(cache, RecurrentState)
    d = mixer.cfg.head_dim
    assert cache.state is not None and cache.norm is not None
    assert cache.state.shape == (2, mixer.cfg.n_heads, d, d)
    assert cache.norm.shape == (2, mixer.cfg.n_heads, d)
    assert cache.state.dtype == cache.norm.dtype == torch.float32  # float32 whatever the model


def test_state_bytes_constant_in_T(make_mixer: MakeMixer):
    mixer = make_mixer("linear")
    x = torch.randn(2, 13, 32)
    cache = mixer.init_cache(2, torch.device("cpu"), torch.float32)
    with torch.no_grad():
        _, cache = mixer(x[:, :5], torch.arange(5), cache)
        assert cache is not None
        after_5 = cache.nbytes()
        for t in range(5, 13):
            _, cache = mixer(x[:, t : t + 1], torch.tensor([t]), cache)
        assert cache is not None
        assert cache.nbytes() == after_5
    h, d = mixer.cfg.n_heads, mixer.cfg.head_dim
    assert after_5 == 4 * 2 * h * (d * d + d)
