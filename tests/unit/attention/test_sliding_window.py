"""Tests for sliding-window attention, its ring-buffer cache and the learned sink logit."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

import pytest
import torch

from attnlab.attention.base import Mixer, MixerConfig
from attnlab.attention.cache import RingKVCache
from attnlab.attention.mha import MHA
from attnlab.attention.registry import build_mixer, mixer_class
from attnlab.attention.sliding_window import SlidingWindow, SlidingWindowSink
from attnlab.positional.base import NoPE, PositionalScheme

pytestmark = pytest.mark.unit

MakeMixer = Callable[..., Mixer]


def _sw(mixer: Mixer) -> SlidingWindow:
    assert isinstance(mixer, SlidingWindow)
    return mixer


def _qkv(mixer: SlidingWindow, x: torch.Tensor, positions: torch.Tensor):
    """Per-head q, k, v ``[B, H, T, d]`` (keys already rotated) from the module's weights."""
    B, T, _ = x.shape
    d = mixer.cfg.head_dim
    q = mixer.W_q(x).view(B, T, mixer.cfg.n_heads, d).transpose(1, 2)
    k = mixer.W_k(x).view(B, T, mixer.n_kv_heads, d).transpose(1, 2)
    v = mixer.W_v(x).view(B, T, mixer.n_kv_heads, d).transpose(1, 2)
    return mixer.pos.rotate(q, positions), mixer.pos.rotate(k, positions), v


def _naive_windowed(mixer: SlidingWindow, x: torch.Tensor, window: int) -> torch.Tensor:
    """Per-head, per-query loop with the mask ``i - W < j <= i`` written out as a range.

    Independent of ``build_mask`` and ``softmax_attention``; a learned sink adds ``exp(b_h)``
    to the denominator (gpt-oss): ``a_ij = exp(z_ij) / (exp(b_h) + sum_k exp(z_ik))``.
    """
    B, T, _ = x.shape
    H, d = mixer.cfg.n_heads, mixer.cfg.head_dim
    group = H // mixer.n_kv_heads
    q, k, v = _qkv(mixer, x, torch.arange(T))
    out = torch.zeros(B, H, T, d, dtype=x.dtype)
    for b in range(B):
        for h in range(H):
            for i in range(T):
                js = range(max(0, i - window + 1), i + 1)
                z = torch.stack([(q[b, h, i] * k[b, h // group, j]).sum() / d**0.5 for j in js])
                denom = z.exp().sum()
                if mixer.sink_logit is not None:
                    denom = denom + mixer.sink_logit[h].exp()
                for a, j in zip(z.exp() / denom, js, strict=True):
                    out[b, h, i] += a * v[b, h // group, j]
    return mixer.W_o(out.transpose(1, 2).reshape(B, T, -1))


def _decode(mixer: Mixer, x: torch.Tensor, n_prefill: int):
    """Prefill ``x[:, :n_prefill]`` in one call, then single steps; returns outputs and cache."""
    cache = mixer.init_cache(x.shape[0], torch.device("cpu"), x.dtype)
    outputs = []
    if n_prefill:
        y, cache = mixer(x[:, :n_prefill], torch.arange(n_prefill), cache)
        outputs.append(y)
    for t in range(n_prefill, x.shape[1]):
        y, cache = mixer(x[:, t : t + 1], torch.tensor([t]), cache)
        outputs.append(y)
    return torch.cat(outputs, dim=1), cache


@pytest.mark.parametrize("name", ["sliding_window", "sliding_window_sink"])
def test_matches_dense_masked_reference(make_mixer: MakeMixer, name: str):
    mixer = _sw(make_mixer(name, window=4)).double()
    if mixer.sink_logit is not None:
        torch.nn.init.normal_(mixer.sink_logit)
    x = torch.randn(2, 11, 32, dtype=torch.float64)
    y, _ = mixer(x, torch.arange(11))
    torch.testing.assert_close(y, _naive_windowed(mixer, x, 4), atol=1e-10, rtol=0)


def test_window_actually_restricts_reads(make_mixer: MakeMixer):
    mixer = make_mixer("sliding_window", window=4)
    x = torch.randn(1, 12, 32)
    changed = x.clone()
    changed[:, 0] += 1.0  # position 0 is visible to queries 0..3 only
    with torch.no_grad():
        y, _ = mixer(x, torch.arange(12))
        y2, _ = mixer(changed, torch.arange(12))
    torch.testing.assert_close(y2[:, 4:], y[:, 4:], atol=1e-6, rtol=0)
    assert not torch.allclose(y2[:, :4], y[:, :4])


@pytest.mark.parametrize("window", [13, 40])
def test_window_ge_T_equals_full_causal(make_mixer: MakeMixer, window: int):
    windowed = make_mixer("sliding_window", window=window)
    dense = make_mixer("gqa")  # same H_kv as the sliding mixer (the tiny cfg's n_kv_heads=2)
    dense.load_state_dict(windowed.state_dict())
    x = torch.randn(2, 13, 32)
    with torch.no_grad():
        y, _ = windowed(x, torch.arange(13))
        expected, _ = dense(x, torch.arange(13))
    assert bool(torch.isfinite(y).all())
    torch.testing.assert_close(y, expected, atol=1e-6, rtol=1e-5)


def test_window_one_attends_only_to_self(make_mixer: MakeMixer):
    mixer = _sw(make_mixer("sliding_window", window=1))
    x = torch.randn(2, 7, 32)
    with torch.no_grad():
        y, _ = mixer(x, torch.arange(7))
        _, _, v = _qkv(mixer, x, torch.arange(7))
        group = mixer.cfg.n_heads // mixer.n_kv_heads
        own_values = v.repeat_interleave(group, dim=1)  # softmax over one key is weight 1
        expected = mixer.W_o(own_values.transpose(1, 2).reshape(2, 7, -1))
    torch.testing.assert_close(y, expected, atol=1e-6, rtol=1e-5)


def test_ring_buffer_wraps_in_order(make_mixer: MakeMixer):
    mixer = _sw(make_mixer("sliding_window", window=4))
    x = torch.randn(1, 11, 32)
    with torch.no_grad():
        full, _ = mixer(x, torch.arange(11))
        cache = mixer.init_cache(1, torch.device("cpu"), torch.float32)
        for t in range(11):
            y, cache = mixer(x[:, t : t + 1], torch.tensor([t]), cache)
            torch.testing.assert_close(y, full[:, t : t + 1], atol=1e-5, rtol=1e-4)
            assert isinstance(cache, RingKVCache) and cache.k is not None
            assert cache.k.shape[-2] == min(t + 1, 4)
        # Token p lives in slot p % 4, holding the key rotated by its absolute position.
        assert isinstance(cache, RingKVCache) and cache.k is not None
        _, k, _ = _qkv(mixer, x, torch.arange(11))
        for p in range(7, 11):
            torch.testing.assert_close(cache.k[..., p % 4, :], k[..., p, :], atol=1e-6, rtol=0)


def test_prefill_longer_than_window_matches_full(make_mixer: MakeMixer):
    mixer = make_mixer("sliding_window", window=4)
    x = torch.randn(2, 12, 32)
    with torch.no_grad():
        full, _ = mixer(x, torch.arange(12))
        mixed, cache = _decode(mixer, x, 9)
    torch.testing.assert_close(mixed, full, atol=1e-5, rtol=1e-4)
    assert isinstance(cache, RingKVCache) and cache.k is not None and cache.k.shape[-2] == 4


def test_sink_logit_matches_gpt_oss_formula(make_mixer: MakeMixer):
    mixer = _sw(make_mixer("sliding_window_sink", window=4))
    assert mixer.sink_logit is not None
    with torch.no_grad():
        mixer.sink_logit.copy_(torch.tensor([-1.0, 0.5, 2.0, 4.0]))
    x = torch.randn(1, 9, 32)
    plain = _sw(make_mixer("sliding_window", window=4))
    plain.load_state_dict({k: v for k, v in mixer.state_dict().items() if k != "sink_logit"})
    with torch.no_grad():
        y, _ = mixer(x, torch.arange(9))
        y_plain, _ = plain(x, torch.arange(9))
    torch.testing.assert_close(y, _naive_windowed(mixer, x, 4), atol=1e-5, rtol=1e-4)
    assert not torch.allclose(y, y_plain)  # the sink really removes mass from the values
    # A very negative b_h makes e^b_h vanish, recovering the plain windowed softmax.
    with torch.no_grad():
        mixer.sink_logit.fill_(-60.0)
        y_off, _ = mixer(x, torch.arange(9))
    torch.testing.assert_close(y_off, y_plain, atol=1e-5, rtol=1e-4)


def test_sink_variant_registration(make_mixer: MakeMixer):
    assert mixer_class("sliding_window") is SlidingWindow
    assert mixer_class("sliding_window_sink") is SlidingWindowSink
    assert issubclass(SlidingWindowSink, SlidingWindow) and issubclass(SlidingWindow, MHA)
    assert _sw(make_mixer("sliding_window")).sink_logit is None
    sink = _sw(make_mixer("sliding_window_sink"))
    assert sink.sink_logit is not None and sink.sink_logit.shape == (4,)


def test_cache_bytes_saturate_at_window(make_mixer: MakeMixer):
    mixer = make_mixer("sliding_window", window=4)  # tiny cfg: n_kv_heads=2, head_dim=8
    per_token = 2 * 2 * 8 * 4  # K and V, H_kv, d, float32
    assert mixer.cache_bytes(0, torch.float32) == 0
    assert mixer.cache_bytes(3, torch.float32) == 3 * per_token
    assert mixer.cache_bytes(4, torch.float32) == 4 * per_token
    assert mixer.cache_bytes(1000, torch.float32, batch=2) == 2 * 4 * per_token
    assert mixer.cache_bytes(1000, torch.bfloat16) == 4 * per_token // 2
    x = torch.randn(2, 10, 32)
    with torch.no_grad():
        for t in (3, 4, 10):
            _, cache = _decode(mixer, x[:, :t], 1)
            assert cache is not None
            assert cache.nbytes() == mixer.cache_bytes(t, torch.float32, batch=2)


def test_uses_cfg_kv_heads_and_allows_full_heads(tiny_mixer_cfg: MixerConfig):
    pos = NoPE(d_model=32, n_heads=4, head_dim=8, max_seq_len=64)
    assert _sw(build_mixer("sliding_window", tiny_mixer_cfg, pos, 0)).n_kv_heads == 2
    full = dataclasses.replace(tiny_mixer_cfg, n_kv_heads=4)
    assert _sw(build_mixer("sliding_window", full, pos, 0)).n_kv_heads == 4


@pytest.mark.parametrize("window", [0, -3])
def test_rejects_non_positive_window(tiny_mixer_cfg: MixerConfig, window: int):
    pos = NoPE(d_model=32, n_heads=4, head_dim=8, max_seq_len=64)
    with pytest.raises(ValueError, match="window"):
        build_mixer("sliding_window", tiny_mixer_cfg, pos, 0, window=window)


class _LinearBias(PositionalScheme):
    """Stub ALiBi-like scheme: logit bias ``-slope_h * (i - j)`` (a function of key position)."""

    name = "stub-linear-bias"
    kind = "bias"
    slopes = (0.5, 0.25, 0.125, 0.0625)

    def score_bias(self, q: torch.Tensor, q_pos: torch.Tensor, k_pos: torch.Tensor):
        slopes = torch.tensor(self.slopes, dtype=q.dtype).view(1, -1, 1, 1)
        return -slopes * (q_pos[:, None] - k_pos[None, :]).to(q.dtype)


def test_positional_bias_scheme_matches_naive_window_and_ring_decode(
    tiny_mixer_cfg: MixerConfig,
):
    pos = _LinearBias(d_model=32, n_heads=4, head_dim=8, max_seq_len=64)
    mixer = _sw(build_mixer("sliding_window", tiny_mixer_cfg, pos, 0, window=4)).double()
    x = torch.randn(2, 12, 32, dtype=torch.float64)
    with torch.no_grad():
        full, _ = mixer(x, torch.arange(12))
        # Independent reference: per-head loop, bias added to each in-window logit.
        q, k, v = _qkv(mixer, x, torch.arange(12))
        d, group = 8, 2
        out = torch.zeros(2, 4, 12, d, dtype=x.dtype)
        for b in range(2):
            for h in range(4):
                for i in range(12):
                    js = range(max(0, i - 3), i + 1)
                    z = torch.stack(
                        [
                            (q[b, h, i] * k[b, h // group, j]).sum() / d**0.5
                            - _LinearBias.slopes[h] * (i - j)
                            for j in js
                        ]
                    )
                    for a, j in zip(torch.softmax(z, 0), js, strict=True):
                        out[b, h, i] += a * v[b, h // group, j]
        expected = mixer.W_o(out.transpose(1, 2).reshape(2, 12, -1))
        # Ring decode (prefill longer than the window, then wrapping steps) uses the ring's
        # returned key positions for the bias.
        mixed, _ = _decode(mixer, x, 9)
    torch.testing.assert_close(full, expected, atol=1e-10, rtol=0)
    torch.testing.assert_close(mixed, full, atol=1e-10, rtol=0)
    assert "bias" in SlidingWindow.accepts


@pytest.mark.parametrize("qk_norm", [False, True])
def test_sdpa_fast_path_matches_reference(make_mixer: MakeMixer, qk_norm: bool):
    """The fused kernel gets the ring mask: full forward, and ring decode past the window."""
    ref = _sw(make_mixer("sliding_window", window=4, qk_norm=qk_norm)).double()
    fast = _sw(make_mixer("sliding_window", window=4, qk_norm=qk_norm, impl="sdpa")).double()
    fast.load_state_dict(ref.state_dict())
    x = torch.randn(2, 13, 32, dtype=torch.float64)
    with torch.no_grad():
        expected, _ = ref(x, torch.arange(13))
        full, _ = fast(x, torch.arange(13))
        stepped, _ = _decode(fast, x, 6)
    torch.testing.assert_close(full, expected, atol=1e-10, rtol=0)
    torch.testing.assert_close(stepped, expected, atol=1e-10, rtol=0)


@pytest.mark.parametrize("name", ["sliding_window", "sliding_window_sink"])
def test_qk_norm_decode_matches_full_and_changes_output(make_mixer: MakeMixer, name: str):
    plain = _sw(make_mixer(name, window=4)).double()
    mixer = _sw(make_mixer(name, window=4, qk_norm=True)).double()
    x = torch.randn(2, 13, 32, dtype=torch.float64) * 5
    with torch.no_grad():
        full, _ = mixer(x, torch.arange(13))
        stepped, cache = _decode(mixer, x, 6)
        unnormalised, _ = plain(x, torch.arange(13))
    torch.testing.assert_close(stepped, full, atol=1e-10, rtol=0)
    assert not torch.allclose(full, unnormalised)
    # Keys are normalised before they are rotated and cached, so each cached head vector has
    # unit RMS (the gain starts at 1).
    assert isinstance(cache, RingKVCache) and cache.k is not None
    rms = cache.k.pow(2).mean(dim=-1).sqrt()
    torch.testing.assert_close(rms, torch.ones_like(rms), atol=1e-4, rtol=0)
