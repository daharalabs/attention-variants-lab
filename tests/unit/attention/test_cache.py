"""Tests for the cache containers."""

from __future__ import annotations

import pytest
import torch

from attnlab.attention.cache import (
    CompositeCache,
    KVCache,
    LatentCache,
    RecurrentState,
    RingKVCache,
)

pytestmark = pytest.mark.unit


def _kv(n: int, start: int = 0, B: int = 1, H: int = 2, d: int = 3):
    """Tensors whose value at each position equals that position, so order is checkable."""
    pos = torch.arange(start, start + n, dtype=torch.float32)
    k = pos.view(1, 1, n, 1).expand(B, H, n, d).clone()
    return k, k + 100


def test_kv_cache_append_and_nbytes():
    B, H, d = 2, 3, 4
    cache = KVCache()
    assert cache.nbytes() == 0
    for _ in range(3):
        k, v = torch.randn(B, H, 2, d), torch.randn(B, H, 2, d)
        K, V = cache.append(k, v)
    assert cache.length == 6
    assert K.shape == (B, H, 6, d) and V is not None and V.shape == (B, H, 6, d)
    assert cache.nbytes() == 2 * B * H * 6 * d * 4


def test_kv_cache_key_only():
    cache = KVCache()
    _, V = cache.append(torch.randn(1, 2, 3, 4), None)
    assert V is None and cache.v is None
    assert cache.nbytes() == 1 * 2 * 3 * 4 * 4


def test_ring_cache_returns_position_order():
    cache = RingKVCache(window=3)
    for t in range(5):
        k, v = _kv(1, start=t)
        K, V, pos = cache.append(k, v)
    assert pos.tolist() == [2, 3, 4]
    assert K[0, 0, :, 0].tolist() == [2.0, 3.0, 4.0]
    assert V is not None and V[0, 0, :, 0].tolist() == [102.0, 103.0, 104.0]
    assert cache.length == 5
    assert cache.k is not None and cache.k.shape[-2] == 3


def test_ring_cache_chunk_longer_than_window():
    cache = RingKVCache(window=4)
    k, v = _kv(5)
    K, V, pos = cache.append(k, v)
    assert pos.tolist() == [0, 1, 2, 3, 4]  # every key the chunk's queries need
    assert cache.k is not None
    assert sorted(cache.k[0, 0, :, 0].tolist()) == [1.0, 2.0, 3.0, 4.0]  # stores last 4 only
    k, v = _kv(1, start=5)
    K, V, pos = cache.append(k, v)
    assert pos.tolist() == [2, 3, 4, 5]
    assert K[0, 0, :, 0].tolist() == [2.0, 3.0, 4.0, 5.0]
    # stored is now 2..5; a chunk of 3 sees the last window-1 = 3 held plus the chunk
    k, v = _kv(3, start=6)
    K, V, pos = cache.append(k, v)
    assert pos.tolist() == [3, 4, 5, 6, 7, 8]
    assert K[0, 0, :, 0].tolist() == [3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    assert V is not None and V[0, 0, :, 0].tolist() == [103.0, 104.0, 105.0, 106.0, 107.0, 108.0]
    assert cache.length == 9


def test_ring_cache_overwrites_slot_pos_mod_window():
    cache = RingKVCache(window=3)
    for t in range(5):
        k, v = _kv(1, start=t)
        cache.append(k, v)
    # Mistral layout: slot = pos % window
    assert cache.k is not None
    assert cache.k[0, 0, :, 0].tolist() == [3.0, 4.0, 2.0]


def test_ring_cache_key_only():
    cache = RingKVCache(window=3)
    for t in range(4):
        k, _ = _kv(1, start=t)
        _, V, pos = cache.append(k)
    assert V is None and cache.v is None
    assert pos.tolist() == [1, 2, 3]
    assert cache.nbytes() == 1 * 2 * 3 * 3 * 4


def test_latent_cache_nbytes():
    c = LatentCache(c_kv=torch.zeros(1, 5, 4), k_rope=torch.zeros(1, 5, 2))
    assert c.nbytes() == (5 * 4 + 5 * 2) * 4
    assert LatentCache().nbytes() == 0


def test_recurrent_state_nbytes_counts_conv():
    s = RecurrentState(
        state=torch.zeros(1, 2, 3, 4),
        norm=torch.zeros(1, 2, 3),
        conv={"q": torch.zeros(1, 6, 3), "k": torch.zeros(1, 6, 3)},
    )
    assert s.nbytes() == (24 + 6 + 18 + 18) * 4
    assert RecurrentState().nbytes() == 0


def test_composite_nbytes_sums_parts():
    a = KVCache(k=torch.zeros(1, 1, 2, 2), v=torch.zeros(1, 1, 2, 2), length=2)
    b = RecurrentState(state=torch.zeros(1, 1, 2, 2))
    comp = CompositeCache(parts={"kv": a, "rec": b}, length=2)
    assert comp.nbytes() == a.nbytes() + b.nbytes() == (8 + 4) * 4
