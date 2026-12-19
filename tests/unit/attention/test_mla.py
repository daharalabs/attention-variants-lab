"""Acceptance tests for multi-head latent attention (issue #6).

The first test rebuilds the whole mechanism from the paper's equations with plain tensor
operations and compares it with the module; the others check the properties that make MLA
worth having: the absorbed decode path is the same function as the naive one, the cache holds
exactly ``d_c + d_R`` numbers per token, and the rotary part is the only place position enters.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import pytest
import torch
from torch import Tensor

from attnlab.attention.base import Mixer, MixerConfig
from attnlab.attention.cache import LatentCache
from attnlab.attention.mla import MLA
from attnlab.attention.registry import build_mixer
from attnlab.positional.registry import build_positional

pytestmark = pytest.mark.unit

MakeMixer = Callable[..., Mixer]
B, T = 2, 13


def _mla(mixer: Mixer) -> MLA:
    assert isinstance(mixer, MLA)
    return mixer


def _x(t: int = T, seed: int = 3, dtype: torch.dtype = torch.float32) -> Tensor:
    return torch.randn(B, t, 32, generator=torch.Generator().manual_seed(seed), dtype=dtype)


def _rms(x: Tensor, gain: Tensor, eps: float = 1e-6) -> Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * gain


def _rope(x: Tensor, positions: Tensor, base: float = 10000.0) -> Tensor:
    """Rotary embedding written with complex numbers: pair (2i, 2i+1) turns by m * theta_i."""
    d = x.shape[-1]
    theta = base ** (-torch.arange(0, d, 2, dtype=x.dtype) / d)
    phase = torch.polar(
        torch.ones(len(positions), d // 2, dtype=x.dtype), positions[:, None] * theta
    )
    rotated = torch.view_as_complex(x.unflatten(-1, (d // 2, 2)).contiguous()) * phase
    return torch.view_as_real(rotated).flatten(-2)


def _reference_forward(mla: MLA, x: Tensor) -> Tensor:
    """Eqs. 9-19 of DeepSeek-V2 for one full sequence, with explicit per-head loops."""
    cfg = mla.cfg
    H, d_h, d_r = cfg.n_heads, cfg.head_dim, mla.rope_dim
    Bsz, Tn, _ = x.shape
    pos = torch.arange(Tn)
    w = {n: p.detach() for n, p in mla.named_parameters()}

    c_kv = _rms(x @ w["W_DKV.weight"].T, w["kv_norm.weight"])  # Eq. 9 (+ the extra RMSNorm)
    c_q = _rms(x @ w["W_DQ.weight"].T, w["q_norm.weight"])  # Eq. 12
    k_c = (c_kv @ w["W_UK.weight"].T).view(Bsz, Tn, H, d_h)  # Eq. 10
    v_c = (c_kv @ w["W_UV.weight"].T).view(Bsz, Tn, H, d_h)  # Eq. 11
    q_c = (c_q @ w["W_UQ.weight"].T).view(Bsz, Tn, H, d_h)  # Eq. 13
    q_r = _rope((c_q @ w["W_QR.weight"].T).view(Bsz, Tn, H, d_r).transpose(1, 2), pos)  # Eq. 14
    k_r = _rope((x @ w["W_KR.weight"].T)[:, None], pos)[:, 0]  # Eq. 15, shared by all heads

    causal = torch.tril(torch.ones(Tn, Tn, dtype=torch.bool))
    heads = []
    for h in range(H):
        q = torch.cat([q_c[:, :, h], q_r[:, h]], dim=-1)  # Eq. 16
        k = torch.cat([k_c[:, :, h], k_r], dim=-1)  # Eq. 17
        scores = q @ k.transpose(-1, -2) / math.sqrt(d_h + d_r)  # Eq. 18
        weights = scores.masked_fill(~causal, float("-inf")).softmax(-1)
        heads.append(weights @ v_c[:, :, h])
    return torch.cat(heads, dim=-1) @ w["W_o.weight"].T


def test_mla_naive_matches_independent_formula(make_mixer: MakeMixer):
    mla = _mla(make_mixer("mla")).double()
    x = _x(dtype=torch.float64)
    with torch.no_grad():
        y, _ = mla(x, torch.arange(T))
        expected = _reference_forward(mla, x)
    torch.testing.assert_close(y, expected, atol=1e-10, rtol=1e-9)


def test_mla_default_sizes_follow_deepseek_ratios(make_mixer: MakeMixer):
    mla = _mla(make_mixer("mla"))  # head_dim = 8
    assert (mla.kv_latent_dim, mla.q_latent_dim, mla.rope_dim) == (32, 96, 4)


def test_absorbed_decode_equals_naive(make_mixer: MakeMixer):
    absorbed = _mla(make_mixer("mla", absorb=True)).double()
    naive = _mla(make_mixer("mla", absorb=False)).double()
    naive.load_state_dict(absorbed.state_dict())
    x = _x(dtype=torch.float64)
    cpu = torch.device("cpu")
    for n_prefill in (5, 0):  # a prefill chunk then single steps, and single steps from scratch
        outs: list[Tensor] = []
        for mixer in (absorbed, naive):
            cache = mixer.init_cache(B, cpu, torch.float64)
            pieces = []
            with torch.no_grad():
                if n_prefill:
                    pieces.append(mixer(x[:, :n_prefill], torch.arange(n_prefill), cache)[0])
                for t in range(n_prefill, T):
                    pieces.append(mixer(x[:, t : t + 1], torch.tensor([t]), cache)[0])
            outs.append(torch.cat(pieces, dim=1))
        torch.testing.assert_close(outs[0], outs[1], atol=1e-10, rtol=0)


def test_absorbed_decode_matches_full_forward(make_mixer: MakeMixer):
    # The naive full forward is the paper's definition; the absorbed step must reproduce it.
    mla = _mla(make_mixer("mla", absorb=True)).double()
    x = _x(dtype=torch.float64)
    cache = mla.init_cache(B, torch.device("cpu"), torch.float64)
    with torch.no_grad():
        full, _ = mla(x, torch.arange(T))
        steps = [mla(x[:, t : t + 1], torch.tensor([t]), cache)[0] for t in range(T)]
    torch.testing.assert_close(torch.cat(steps, dim=1), full, atol=1e-10, rtol=0)


def test_mla_cache_bytes_formula(make_mixer: MakeMixer):
    mla = _mla(make_mixer("mla", kv_latent_dim=16, rope_dim=2))
    cache = mla.init_cache(B, torch.device("cpu"), torch.float32)
    x = _x()
    with torch.no_grad():
        mla(x[:, :5], torch.arange(5), cache)
        for t in range(5, T):
            mla(x[:, t : t + 1], torch.tensor([t]), cache)
    assert isinstance(cache, LatentCache)
    assert cache.c_kv is not None and cache.c_kv.shape == (B, T, 16)
    assert cache.k_rope is not None and cache.k_rope.shape == (B, T, 2)
    assert cache.nbytes() == (16 + 2) * T * B * 4
    assert mla.cache_bytes(T, torch.float32, batch=B) == cache.nbytes()
    assert mla.cache_bytes(T, torch.bfloat16) == (16 + 2) * T * 2


def test_mla_cache_is_smaller_than_mha(make_mixer: MakeMixer):
    mla, mha = make_mixer("mla"), make_mixer("mha")
    # (d_c + d_R) = 36 numbers per token against 2 * H * d = 64 for MHA at these tiny sizes.
    assert mla.cache_bytes(100, torch.float32) < mha.cache_bytes(100, torch.float32)


@pytest.mark.parametrize("scheme", ["alibi", "t5", "shaw"])
def test_mla_rejects_bias_schemes(tiny_mixer_cfg: MixerConfig, scheme: str):
    positional = build_positional(scheme, d_model=32, n_heads=4, head_dim=8, max_seq_len=64)
    with pytest.raises(ValueError, match=f"MLA cannot use positional scheme '{scheme}'"):
        build_mixer("mla", tiny_mixer_cfg, positional, 0)


@pytest.mark.parametrize("kwargs", [{"rope_dim": 3}, {"rope_dim": 0}, {"kv_latent_dim": 0}])
def test_mla_rejects_bad_sizes(make_mixer: MakeMixer, kwargs: dict[str, int]):
    with pytest.raises(ValueError):
        make_mixer("mla", **kwargs)


def test_mla_cache_holds_rotated_rope_key(make_mixer: MakeMixer):
    mla = _mla(make_mixer("mla"))  # RoPE
    x = _x()
    cache = mla.init_cache(B, torch.device("cpu"), torch.float32)
    with torch.no_grad():
        mla(x, torch.arange(T), cache)
        raw = mla.W_KR(x)
    assert cache.k_rope is not None
    torch.testing.assert_close(cache.k_rope[:, 0], raw[:, 0])  # angle 0 at position 0
    assert not torch.allclose(cache.k_rope[:, 1:], raw[:, 1:])
    torch.testing.assert_close(cache.k_rope, _rope(raw[:, None], torch.arange(T))[:, 0])


def test_mla_nope_has_no_rotation(make_mixer: MakeMixer):
    mla = _mla(make_mixer("mla", positional="nope"))
    x = _x()
    cache = mla.init_cache(B, torch.device("cpu"), torch.float32)
    with torch.no_grad():
        y, _ = mla(x, torch.arange(T), cache)
        raw = mla.W_KR(x)
        assert cache.k_rope is not None
        torch.testing.assert_close(cache.k_rope, raw)  # stored as projected, never rotated
        # Position enters nowhere, so only the causal mask orders tokens: causality still holds.
        perturbed = x.clone()
        perturbed[:, 7:] += torch.randn_like(perturbed[:, 7:])
        y2, _ = mla(perturbed, torch.arange(T))
    torch.testing.assert_close(y2[:, :7], y[:, :7], atol=1e-6, rtol=0)


def test_mla_rope_depends_on_relative_position_only(make_mixer: MakeMixer):
    # The same tokens at shifted absolute positions give the same output under RoPE (the score
    # depends on m - n only), and a NoPE model, which ignores positions altogether, does too.
    x = _x(dtype=torch.float64)
    for positional in ("rope", "nope"):
        mla = _mla(make_mixer("mla", positional=positional)).double()
        with torch.no_grad():
            a, _ = mla(x, torch.arange(T))
            b, _ = mla(x, torch.arange(T) + 11)
        torch.testing.assert_close(a, b, atol=1e-9, rtol=0)
