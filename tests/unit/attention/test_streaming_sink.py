"""Tests for StreamingLLM attention sinks: sink tokens kept forever plus a rolling window."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from attnlab.attention.base import Mixer, MixerConfig
from attnlab.attention.cache import CompositeCache, KVCache, RingKVCache
from attnlab.attention.mha import MHA
from attnlab.attention.registry import build_mixer, mixer_class
from attnlab.attention.streaming_sink import StreamingSink
from attnlab.positional.base import NoPE

pytestmark = pytest.mark.unit

MakeMixer = Callable[..., Mixer]


def _ss(mixer: Mixer) -> StreamingSink:
    assert isinstance(mixer, StreamingSink)
    return mixer


def _raw_qkv(mixer: StreamingSink, x: torch.Tensor):
    """Per-head q, k, v ``[B, H, T, d]`` straight from the projections (nothing rotated)."""
    B, T, _ = x.shape
    d = mixer.cfg.head_dim
    q = mixer.W_q(x).view(B, T, mixer.cfg.n_heads, d).transpose(1, 2)
    k = mixer.W_k(x).view(B, T, mixer.n_kv_heads, d).transpose(1, 2)
    v = mixer.W_v(x).view(B, T, mixer.n_kv_heads, d).transpose(1, 2)
    return q, k, v


def _naive_sink_window(mixer: StreamingSink, x: torch.Tensor) -> torch.Tensor:
    """Per-head, per-query loop with the visible set written out as an explicit key list:
    key ``j`` is read by query ``i`` iff ``j <= i`` and (``j < n_sink`` or ``i - j < W``).

    Independent of ``build_mask`` and ``softmax_attention``.
    """
    B, T, _ = x.shape
    H, d = mixer.cfg.n_heads, mixer.cfg.head_dim
    group = H // mixer.n_kv_heads
    positions = torch.arange(T)
    q, k, v = _raw_qkv(mixer, x)
    q, k = mixer.pos.rotate(q, positions), mixer.pos.rotate(k, positions)
    out = torch.zeros(B, H, T, d, dtype=x.dtype)
    for b in range(B):
        for h in range(H):
            for i in range(T):
                js = [j for j in range(i + 1) if j < mixer.n_sink or i - j < mixer.window]
                z = torch.stack([(q[b, h, i] * k[b, h // group, j]).sum() / d**0.5 for j in js])
                for a, j in zip(torch.softmax(z, 0), js, strict=True):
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


def test_matches_dense_sink_window_mask(make_mixer: MakeMixer):
    mixer = _ss(make_mixer("streaming_sink", n_sink=2, window=4)).double()
    x = torch.randn(2, 12, 32, dtype=torch.float64)
    with torch.no_grad():
        y, _ = mixer(x, torch.arange(12))
    torch.testing.assert_close(y, _naive_sink_window(mixer, x), atol=1e-10, rtol=0)


def test_sinks_extend_reach_beyond_the_window(make_mixer: MakeMixer):
    mixer = _ss(make_mixer("streaming_sink", n_sink=2, window=4))
    x = torch.randn(1, 12, 32)
    changed = x.clone()
    changed[:, 0] += 1.0  # position 0 is a sink: every later query still reads it
    changed_mid = x.clone()
    changed_mid[:, 4] += 1.0  # position 4 is outside the window of queries 8 and later
    with torch.no_grad():
        y, _ = mixer(x, torch.arange(12))
        y_sink, _ = mixer(changed, torch.arange(12))
        y_mid, _ = mixer(changed_mid, torch.arange(12))
    assert not torch.allclose(y_sink[:, 8:], y[:, 8:])
    torch.testing.assert_close(y_mid[:, 8:], y[:, 8:], atol=1e-6, rtol=0)


def test_cache_holds_first_k_tokens_forever(make_mixer: MakeMixer):
    mixer = _ss(make_mixer("streaming_sink", n_sink=4, window=4))
    x = torch.randn(1, 50, 32)
    with torch.no_grad():
        _, cache = _decode(mixer, x, 1)
        _, k, _ = _raw_qkv(mixer, x)
    assert isinstance(cache, CompositeCache)
    sink, recent = cache.parts["sink"], cache.parts["recent"]
    assert isinstance(sink, KVCache) and isinstance(recent, RingKVCache)
    assert sink.k is not None and recent.k is not None
    # Positions 0..3 are still there after 50 tokens, untouched (and un-rotated).
    torch.testing.assert_close(sink.k, k[:, :, :4], atol=1e-6, rtol=0)
    assert sink.k.shape[-2] == 4 and recent.k.shape[-2] == 4
    assert cache.length == 50


def test_cache_stores_unrotated_keys(make_mixer: MakeMixer):
    mixer = _ss(make_mixer("streaming_sink", n_sink=2, window=4))
    x = torch.randn(1, 11, 32)
    with torch.no_grad():
        _, cache = _decode(mixer, x, 5)
        _, k, _ = _raw_qkv(mixer, x)
    assert isinstance(cache, CompositeCache)
    recent = cache.parts["recent"]
    assert isinstance(recent, RingKVCache) and recent.k is not None
    # Ring slot s holds the s-th last-four non-sink token: ring index p - n_sink = 7..10.
    for p in range(7, 11):
        torch.testing.assert_close(recent.k[..., (p - 2) % 4, :], k[..., p, :], atol=1e-6, rtol=0)


def test_reindex_false_decode_equals_full(make_mixer: MakeMixer):
    mixer = make_mixer("streaming_sink", n_sink=2, window=4, reindex_positions=False)
    x = torch.randn(2, 13, 32)
    with torch.no_grad():
        full, _ = mixer(x, torch.arange(13))
        for n_prefill in (0, 1, 2, 3, 5, 9):  # before, at, across and beyond the sink boundary
            stepped, _ = _decode(mixer, x, n_prefill)
            torch.testing.assert_close(stepped, full, atol=1e-5, rtol=1e-4)


def test_reindexed_positions_are_bounded(make_mixer: MakeMixer):
    mixer = _ss(make_mixer("streaming_sink", n_sink=2, window=4, reindex_positions=True))
    x = torch.randn(1, 40, 32)
    cache = mixer.init_cache(1, torch.device("cpu"), torch.float32)
    with torch.no_grad():
        for t in range(40):
            _, cache = mixer(x[:, t : t + 1], torch.tensor([t]), cache)
            assert int(mixer.last_key_positions.max()) <= 2 + 4
            assert mixer.last_key_positions.tolist() == list(range(min(t + 1, 6)))
    # Without re-indexing the rotation positions are the true ones and grow with the stream.
    plain = _ss(make_mixer("streaming_sink", n_sink=2, window=4, reindex_positions=False))
    cache = plain.init_cache(1, torch.device("cpu"), torch.float32)
    with torch.no_grad():
        for t in range(40):
            _, cache = plain(x[:, t : t + 1], torch.tensor([t]), cache)
    assert plain.last_key_positions.tolist() == [0, 1, 36, 37, 38, 39]


def test_reindexed_step_equals_attention_over_the_compacted_sequence(make_mixer: MakeMixer):
    """The paper's example: cache tokens 0-3 and 6-8 decoding token 9 sit at slots 0..7.

    With no layer below, a token's un-rotated key depends only on its own input, so the
    re-indexed decode step must equal an ordinary full forward over the compacted sequence
    ``x[[0, 1, 2, 3, 6, 7, 8, 9]]`` at positions 0..7, read at its last query.
    """
    streaming = _ss(
        make_mixer("streaming_sink", n_sink=4, window=4, reindex_positions=True)
    ).double()
    x = torch.randn(1, 10, 32, dtype=torch.float64)
    with torch.no_grad():
        stepped, _ = _decode(streaming, x, 1)
        assert streaming.last_key_positions.tolist() == list(range(8))
        kept = x[:, [0, 1, 2, 3, 6, 7, 8, 9]]
        plain = _ss(make_mixer("streaming_sink", n_sink=4, window=4)).double()
        plain.load_state_dict(streaming.state_dict())
        compact, _ = plain(kept, torch.arange(8))
    torch.testing.assert_close(stepped[:, -1], compact[:, -1], atol=1e-10, rtol=0)
    # Before any eviction the two modes agree; afterwards re-indexing changes the output.
    plain_full, _ = plain(x, torch.arange(10))
    torch.testing.assert_close(stepped[:, :8], plain_full[:, :8], atol=1e-10, rtol=0)
    assert not torch.allclose(stepped[:, 9], plain_full[:, 9])


def test_reindex_without_a_cache_uses_true_positions(make_mixer: MakeMixer):
    x = torch.randn(1, 13, 32)
    a = _ss(make_mixer("streaming_sink", reindex_positions=True))
    b = _ss(make_mixer("streaming_sink", reindex_positions=False))
    with torch.no_grad():
        ya, _ = a(x, torch.arange(13))
        yb, _ = b(x, torch.arange(13))
    torch.testing.assert_close(ya, yb, atol=1e-6, rtol=0)
    assert a.last_key_positions.tolist() == list(range(13))


def test_window_and_sinks_cover_everything_equals_full_causal(make_mixer: MakeMixer):
    streaming = make_mixer("streaming_sink", n_sink=2, window=13)
    dense = make_mixer("gqa")  # same H_kv as the tiny cfg's n_kv_heads=2
    dense.load_state_dict(streaming.state_dict())
    x = torch.randn(2, 13, 32)
    with torch.no_grad():
        y, _ = streaming(x, torch.arange(13))
        expected, _ = dense(x, torch.arange(13))
    torch.testing.assert_close(y, expected, atol=1e-6, rtol=1e-5)


def test_zero_sinks_is_a_sliding_window(make_mixer: MakeMixer):
    streaming = make_mixer("streaming_sink", n_sink=0, window=4)
    sliding = make_mixer("sliding_window", window=4)
    sliding.load_state_dict(streaming.state_dict())
    x = torch.randn(2, 13, 32)
    with torch.no_grad():
        y, _ = streaming(x, torch.arange(13))
        expected, _ = sliding(x, torch.arange(13))
        stepped, _ = _decode(streaming, x, 3)
    torch.testing.assert_close(y, expected, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(stepped, expected, atol=1e-5, rtol=1e-4)


def test_cache_bytes_follow_the_formula(make_mixer: MakeMixer):
    mixer = make_mixer("streaming_sink", n_sink=2, window=4)  # tiny cfg: n_kv_heads=2, d=8
    per_token = 2 * 2 * 8 * 4  # K and V, H_kv, d, float32
    held = {0: 0, 1: 1, 2: 2, 3: 3, 6: 6, 7: 6, 1000: 6}
    for context_len, tokens in held.items():
        assert mixer.cache_bytes(context_len, torch.float32) == tokens * per_token
    assert mixer.cache_bytes(1000, torch.float32, batch=2) == 2 * 6 * per_token
    assert mixer.cache_bytes(1000, torch.bfloat16) == 6 * per_token // 2
    x = torch.randn(2, 12, 32)
    with torch.no_grad():
        for t in (1, 2, 3, 6, 7, 12):
            _, cache = _decode(mixer, x[:, :t], 1)
            assert cache is not None
            assert cache.nbytes() == mixer.cache_bytes(t, torch.float32, batch=2)


def test_registration_and_inheritance():
    assert mixer_class("streaming_sink") is StreamingSink
    assert issubclass(StreamingSink, MHA)
    assert "bias" in StreamingSink.accepts and "rotary" in StreamingSink.accepts


@pytest.mark.parametrize("kwargs", [{"n_sink": -1}, {"window": 0}, {"window": -3}])
def test_rejects_invalid_sizes(tiny_mixer_cfg: MixerConfig, kwargs: dict[str, int]):
    pos = NoPE(d_model=32, n_heads=4, head_dim=8, max_seq_len=64)
    with pytest.raises(ValueError, match=r"n_sink|window"):
        build_mixer("streaming_sink", tiny_mixer_cfg, pos, 0, **kwargs)


@pytest.mark.parametrize("qk_norm", [False, True])
def test_sdpa_fast_path_matches_reference(make_mixer: MakeMixer, qk_norm: bool):
    """The fused kernel gets the sink-plus-window mask, with the sink/ring cache layout."""
    kwargs = {"n_sink": 2, "window": 4, "qk_norm": qk_norm}
    ref = _ss(make_mixer("streaming_sink", **kwargs)).double()
    fast = _ss(make_mixer("streaming_sink", impl="sdpa", **kwargs)).double()
    fast.load_state_dict(ref.state_dict())
    x = torch.randn(2, 13, 32, dtype=torch.float64)
    with torch.no_grad():
        expected, _ = ref(x, torch.arange(13))
        full, _ = fast(x, torch.arange(13))
        for n_prefill in (0, 1, 5):  # before, inside and beyond the sink boundary
            stepped, _ = _decode(fast, x, n_prefill)
            torch.testing.assert_close(stepped, expected, atol=1e-10, rtol=0)
    torch.testing.assert_close(full, expected, atol=1e-10, rtol=0)


def test_qk_norm_decode_matches_full_and_changes_output(make_mixer: MakeMixer):
    plain = _ss(make_mixer("streaming_sink", n_sink=2, window=4)).double()
    mixer = _ss(make_mixer("streaming_sink", n_sink=2, window=4, qk_norm=True)).double()
    x = torch.randn(2, 13, 32, dtype=torch.float64) * 5
    with torch.no_grad():
        full, _ = mixer(x, torch.arange(13))
        stepped, cache = _decode(mixer, x, 5)
        unnormalised, _ = plain(x, torch.arange(13))
    torch.testing.assert_close(stepped, full, atol=1e-10, rtol=0)
    assert not torch.allclose(full, unnormalised)
    # The cache holds the normalised, un-rotated keys: unit RMS in the sinks and in the ring.
    assert isinstance(cache, CompositeCache)
    for part in cache.parts.values():
        assert isinstance(part, KVCache | RingKVCache) and part.k is not None
        rms = part.k.pow(2).mean(dim=-1).sqrt()
        torch.testing.assert_close(rms, torch.ones_like(rms), atol=1e-4, rtol=0)
