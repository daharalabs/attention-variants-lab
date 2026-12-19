"""Tests for the T5 relative position bias."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable

import pytest
import torch
from torch import nn

from attnlab.attention.base import Mixer
from attnlab.attention.mha import MHA
from attnlab.models.config import ModelConfig
from attnlab.models.decoder import DecoderLM
from attnlab.positional.registry import build_positional
from attnlab.positional.t5_bias import T5RelativeBias, t5_bucket

pytestmark = pytest.mark.unit

DIMS: dict[str, int] = {"d_model": 32, "n_heads": 4, "head_dim": 8, "max_seq_len": 64}


def _buckets_for_distances(distances: list[int]) -> list[int]:
    n = torch.tensor(distances)
    return t5_bucket(n, torch.zeros_like(n)).diagonal().tolist()


def test_t5_is_registered_as_shared_bias():
    scheme = build_positional("t5", **DIMS)
    assert isinstance(scheme, T5RelativeBias)
    assert scheme.name == "t5" and scheme.kind == "bias" and not scheme.per_layer
    assert isinstance(scheme.table, nn.Embedding) and scheme.table.weight.shape == (32, 4)
    assert not scheme.table.weight.any()  # zero init: the model starts position-blind


def test_t5_bucket_exact_then_log():
    # Offsets below num_buckets // 2 = 16 each get their own bucket; the rest grow
    # logarithmically up to max_distance = 128, beyond which everything shares bucket 31.
    exact = list(range(16))
    assert _buckets_for_distances(exact) == exact
    assert _buckets_for_distances([128, 129, 500, 10_000]) == [31, 31, 31, 31]
    # Pinned from the reference function (mesh-tensorflow / Hugging Face T5Attention,
    # bidirectional=False), including the float rounding at bucket edges.
    distances = [16, 17, 19, 20, 24, 31, 32, 40, 50, 64, 100, 127]
    assert _buckets_for_distances(distances) == [16, 16, 17, 17, 19, 21, 21, 23, 24, 26, 30, 31]
    # The map never decreases and never leaves [0, 32).
    every = _buckets_for_distances(list(range(0, 400)))
    assert all(b >= a for a, b in itertools.pairwise(every))
    assert min(every) == 0 and max(every) == 31


def test_t5_bucket_clamps_future_keys_to_bucket_zero():
    q, k = torch.arange(4), torch.arange(4)
    buckets = t5_bucket(q, k)
    future = torch.triu(torch.ones(4, 4, dtype=torch.bool), diagonal=1)
    assert buckets.shape == (4, 4) and bool((buckets[future] == 0).all())
    assert bool((buckets.diagonal() == 0).all())


def test_t5_bucket_respects_num_buckets_and_max_distance():
    n = torch.arange(0, 300)
    b = t5_bucket(n, torch.zeros_like(n), num_buckets=16, max_distance=64).diagonal()
    assert int(b.max()) == 15 and int(b[64]) == 15  # 16 buckets: 0-7 exact, 8-15 log-spaced
    assert bool((b[:8] == torch.arange(8)).all())
    assert bool((b[1:] >= b[:-1]).all())


def test_t5_table_shared_across_layers():
    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=64,
        d_model=32,
        n_layers=2,
        n_heads=4,
        head_dim=8,
        max_seq_len=64,
        positional="t5",
    )
    model = DecoderLM(cfg)
    tables = [m for m in model.modules() if isinstance(m, T5RelativeBias)]
    assert len(tables) == 1
    assert model.block_list[0].mixer.pos is model.block_list[1].mixer.pos
    assert sum(p.numel() for p in model.parameters() if p.shape == (32, 4)) == 32 * 4


def test_t5_matches_naive_loop(make_mixer: Callable[..., Mixer]):
    # b_{bucket(i - j)} added to each head's logit; the bucket is written as an if-chain.
    def bucket(n: int, num_buckets: int = 32, max_distance: int = 128) -> int:
        n = max(n, 0)
        max_exact = num_buckets // 2
        if n < max_exact:
            return n
        log_part = math.log(n / max_exact) / math.log(max_distance / max_exact)
        return min(max_exact + int(log_part * (num_buckets - max_exact)), num_buckets - 1)

    mixer = make_mixer("mha", "t5").double().eval()
    assert isinstance(mixer, MHA)
    pos = mixer.pos
    assert isinstance(pos, T5RelativeBias)
    torch.manual_seed(3)
    pos.table.weight.data = torch.randn(32, 4, dtype=torch.float64)
    T, d, H = 40, 8, 4
    x = torch.randn(1, T, 32, dtype=torch.float64)
    with torch.no_grad():
        got, _ = mixer(x, torch.arange(T))
    q = (x @ mixer.W_q.weight.T).view(T, H, d)
    k = (x @ mixer.W_k.weight.T).view(T, H, d)
    v = (x @ mixer.W_v.weight.T).view(T, H, d)
    out = torch.zeros(T, H, d, dtype=torch.float64)
    for h in range(H):
        for i in range(T):
            scores = torch.stack(
                [
                    q[i, h] @ k[j, h] / math.sqrt(d) + pos.table.weight[bucket(i - j), h]
                    for j in range(i + 1)
                ]
            )
            weights = torch.softmax(scores, dim=0)
            out[i, h] = sum(weights[j] * v[j, h] for j in range(i + 1))
    want = out.reshape(T, H * d) @ mixer.W_o.weight.T
    torch.testing.assert_close(got[0], want, atol=1e-12, rtol=0)


def test_t5_decode_matches_full_with_a_trained_looking_table():
    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=64,
        d_model=32,
        n_layers=2,
        n_heads=4,
        head_dim=8,
        max_seq_len=64,
        positional="t5",
    )
    model = DecoderLM(cfg).eval()
    for module in model.modules():
        if isinstance(module, T5RelativeBias):
            module.table.weight.data.normal_(0, 1.0)  # the zero init would make this vacuous
    idx = torch.randint(0, 64, (2, 21))
    with torch.no_grad():
        full = model(idx).logits
        caches = model.init_caches(2, idx.device, torch.float32)
        steps = [model(idx[:, t : t + 1], caches=caches).logits for t in range(21)]
    torch.testing.assert_close(torch.cat(steps, dim=1), full, atol=1e-5, rtol=0)
