"""Tests for DeltaNet (delta-rule linear attention, no decay)."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from attnlab.attention.base import Mixer
from attnlab.attention.cache import RecurrentState
from attnlab.attention.deltanet import DeltaNet
from attnlab.attention.registry import mixer_class

pytestmark = pytest.mark.unit

MakeMixer = Callable[..., Mixer]


def _deltanet(make_mixer: MakeMixer, **kwargs) -> DeltaNet:
    mixer = make_mixer("deltanet", **kwargs)
    assert isinstance(mixer, DeltaNet)
    return mixer


def test_deltanet_matches_naive_loop(make_mixer: MakeMixer):
    """The module's projections fed to an in-test S_t = S (I - beta k k^T) + beta v k^T loop.

    The loop keeps the state as ``[d_v, d_k]`` (the paper's layout, transposed relative to the
    kernel) and reads ``o_t = S_t q_t``; the module is float64.
    """
    mixer = _deltanet(make_mixer).double()
    B, T = 2, 9
    H, dk, dv = mixer.n_heads, mixer.d_k, mixer.d_v
    x = torch.randn(B, T, mixer.cfg.d_model, dtype=torch.float64)
    with torch.no_grad():
        y, _ = mixer(x, torch.arange(T))
        q, k, v, beta, log_decay, _ = mixer.project_qkv(x, None)
        assert log_decay is None
        q = q * dk**-0.5
        heads = torch.zeros(B, T, H, dv, dtype=torch.float64)
        eye = torch.eye(dk, dtype=torch.float64)
        for b in range(B):
            for h in range(H):
                S = torch.zeros(dv, dk, dtype=torch.float64)
                for t in range(T):
                    kt, vt, bt = k[b, h, t], v[b, h, t], beta[b, h, t]
                    S = S @ (eye - bt * torch.outer(kt, kt)) + bt * torch.outer(vt, kt)
                    o = S @ q[b, h, t]
                    o = o * torch.rsqrt(o.pow(2).mean() + mixer.out_norm.eps)
                    heads[b, t, h] = o * mixer.out_norm.weight
        want = mixer.W_o(heads.reshape(B, T, H * dv))
    torch.testing.assert_close(y, want, atol=1e-9, rtol=0)


def test_qk_are_unit_norm_after_l2(make_mixer: MakeMixer):
    mixer = _deltanet(make_mixer).double()
    x = 3.0 * torch.randn(2, 11, mixer.cfg.d_model, dtype=torch.float64)
    q, k, v, beta, _, _ = mixer.project_qkv(x, None)
    ones = torch.ones(2, mixer.n_heads, 11, dtype=torch.float64)
    torch.testing.assert_close(q.norm(dim=-1), ones, atol=1e-5, rtol=0)
    torch.testing.assert_close(k.norm(dim=-1), ones, atol=1e-5, rtol=0)
    assert q.shape == k.shape == (2, mixer.n_heads, 11, mixer.d_k)
    assert v.shape == (2, mixer.n_heads, 11, mixer.d_v)
    assert beta.shape == (2, mixer.n_heads, 11)
    assert bool((beta > 0).all()) and bool((beta < 1).all())


def test_decode_with_conv_state_equals_full(make_mixer: MakeMixer):
    """Prefill, then one token at a time, with a kernel-4 convolution state carried along."""
    mixer = _deltanet(make_mixer, conv_size=4).double()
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
    assert isinstance(cache, RecurrentState)
    assert set(cache.conv) == {"q", "k", "v"}
    assert cache.conv["q"].shape == (B, mixer.n_heads * mixer.d_k, 3)
    torch.testing.assert_close(torch.cat(outs, dim=1), full, atol=1e-9, rtol=0)


def test_chunk_size_does_not_change_output(make_mixer: MakeMixer):
    x = torch.randn(2, 13, 32)
    positions = torch.arange(13)
    with torch.no_grad():
        small, _ = _deltanet(make_mixer, chunk_size=2)(x, positions)
        large, _ = _deltanet(make_mixer, chunk_size=64)(x, positions)
    torch.testing.assert_close(small, large, atol=1e-5, rtol=1e-4)


def test_class_attributes_and_rotary_rejected(make_mixer: MakeMixer):
    assert mixer_class("deltanet").accepts == frozenset({"none"})
    assert mixer_class("deltanet").cache_kind == "state"
    with pytest.raises(ValueError, match="rope"):
        make_mixer("deltanet", positional="rope")


def test_cache_bytes_constant_in_T_and_match_formula(make_mixer: MakeMixer):
    mixer = _deltanet(make_mixer, conv_size=4)
    B = 2
    cache = mixer.init_cache(B, torch.device("cpu"), torch.float32)
    x = torch.randn(B, 13, 32)
    with torch.no_grad():
        _, cache = mixer(x[:, :5], torch.arange(5), cache)
        after_5 = cache.nbytes() if cache is not None else -1
        for t in range(5, 13):
            _, cache = mixer(x[:, t : t + 1], torch.tensor([t]), cache)
    assert cache is not None
    assert cache.nbytes() == after_5
    h, dk, dv, K = mixer.n_heads, mixer.d_k, mixer.d_v, 4
    expected = 4 * B * h * dk * dv + 4 * B * (K - 1) * (2 * h * dk + h * dv)
    assert after_5 == expected == mixer.cache_bytes(13, torch.float32, batch=B)
    assert mixer.cache_bytes(10_000, torch.float32, batch=B) == expected


def test_invalid_arguments_raise(make_mixer: MakeMixer):
    with pytest.raises(ValueError, match="chunk_size"):
        make_mixer("deltanet", chunk_size=0)
    with pytest.raises(ValueError, match="conv_size"):
        make_mixer("deltanet", conv_size=0)
