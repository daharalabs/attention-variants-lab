"""Tests for ALiBi (attention with linear biases)."""

from __future__ import annotations

import math
from collections.abc import Callable

import pytest
import torch

from attnlab.attention.base import Mixer
from attnlab.attention.mha import MHA
from attnlab.positional.alibi import ALiBi, alibi_slopes
from attnlab.positional.registry import build_positional

pytestmark = pytest.mark.unit

DIMS: dict[str, int] = {"d_model": 32, "n_heads": 4, "head_dim": 8, "max_seq_len": 64}


def test_alibi_is_registered_as_bias():
    scheme = build_positional("alibi", **DIMS)
    assert isinstance(scheme, ALiBi)
    assert scheme.name == "alibi" and scheme.kind == "bias" and not scheme.per_layer
    assert scheme.slopes.shape == (4,)
    assert not any(True for _ in scheme.parameters())  # slopes are fixed, not learned


def test_alibi_slopes_8_heads():
    # The paper: 8 heads use the geometric sequence 1/2^1, 1/2^2, ..., 1/2^8 (p. 5).
    assert alibi_slopes(8) == [2.0**-i for i in range(1, 9)]


def test_alibi_slopes_power_of_two_start_and_ratio():
    # The paper's rule: for n heads the sequence starts at 2^(-8/n) and uses the same value as
    # its ratio. For powers of two the released code agrees with it exactly.
    for n in (1, 2, 4, 16, 32):
        start = 2.0 ** (-8 / n)
        assert alibi_slopes(n) == pytest.approx([start ** (i + 1) for i in range(n)], rel=1e-12)


def test_alibi_slopes_non_power_of_two():
    # The released get_slopes: the closest power of two below n, then every second slope of the
    # sequence for twice that many heads. n=6: pow2(4) + pow2(8)[0::2][:2].
    assert alibi_slopes(6) == [2.0**-2, 2.0**-4, 2.0**-6, 2.0**-8, 2.0**-1, 2.0**-3]
    # n=3: pow2(2) + pow2(4)[0::2][:1]
    assert alibi_slopes(3) == [2.0**-4, 2.0**-8, 2.0**-2]
    assert len(alibi_slopes(12)) == 12 and alibi_slopes(12)[:8] == alibi_slopes(8)


def test_alibi_non_power_of_two_differs_from_the_papers_formula():
    # The paper (p. 5) states the rule for any n: start and ratio 2^(-8/n). The released code,
    # which this module follows, does not use it when n is not a power of two.
    paper = [2.0 ** (-8 * (i + 1) / 12) for i in range(12)]
    assert alibi_slopes(12) != pytest.approx(paper)
    assert alibi_slopes(8) == pytest.approx([2.0 ** (-8 * (i + 1) / 8) for i in range(8)])


def test_alibi_slopes_are_in_unit_interval():
    for n in range(1, 40):
        slopes = alibi_slopes(n)
        assert len(slopes) == n and all(0.0 < s < 1.0 for s in slopes)


def test_alibi_bias_is_linear_in_distance():
    scheme = build_positional("alibi", **DIMS)
    assert isinstance(scheme, ALiBi)
    q_pos, k_pos = torch.arange(6), torch.arange(6)
    bias = scheme.score_bias(torch.zeros(1, 4, 6, 8), q_pos, k_pos)
    assert bias is not None
    bias = bias.expand(1, 4, 6, 6)
    for h, slope in enumerate(alibi_slopes(4)):
        for i in range(6):
            for j in range(i + 1):
                assert bias[0, h, i, j].item() == pytest.approx(-slope * (i - j), rel=1e-6)
    # Equal distance gives an equal bias, whatever the absolute positions.
    torch.testing.assert_close(bias[:, :, 3, 1], bias[:, :, 5, 3])


def test_alibi_bias_uses_absolute_positions_for_decode():
    scheme = build_positional("alibi", **DIMS)
    assert isinstance(scheme, ALiBi)
    full = scheme.score_bias(torch.zeros(1, 4, 9, 8), torch.arange(9), torch.arange(9))
    step = scheme.score_bias(torch.zeros(1, 4, 1, 8), torch.tensor([8]), torch.arange(9))
    assert full is not None and step is not None
    torch.testing.assert_close(step[:, :, 0], full[:, :, 8])


def test_alibi_matches_naive_loop(make_mixer: Callable[..., Mixer]):
    # softmax(q_i K^T / sqrt(d) + m * [-(i-1), ..., -1, 0]) V per head, a float64 loop.
    mixer = make_mixer("mha", "alibi").double().eval()
    assert isinstance(mixer, MHA)
    T, d, H = 7, 8, 4
    x = torch.randn(1, T, 32, dtype=torch.float64)
    with torch.no_grad():
        got, _ = mixer(x, torch.arange(T))
    wq, wk, wv, wo = (mixer.W_q.weight, mixer.W_k.weight, mixer.W_v.weight, mixer.W_o.weight)
    q = (x @ wq.T).view(T, H, d)
    k = (x @ wk.T).view(T, H, d)
    v = (x @ wv.T).view(T, H, d)
    slopes = alibi_slopes(H)
    out = torch.zeros(T, H, d, dtype=torch.float64)
    for h in range(H):
        for i in range(T):
            scores = torch.stack(
                [q[i, h] @ k[j, h] / math.sqrt(d) - slopes[h] * (i - j) for j in range(i + 1)]
            )
            weights = torch.softmax(scores, dim=0)
            out[i, h] = sum(weights[j] * v[j, h] for j in range(i + 1))
    want = out.reshape(T, H * d) @ wo.T
    torch.testing.assert_close(got[0], want, atol=1e-12, rtol=0)
