"""Tests for Shaw et al. relative position representations."""

from __future__ import annotations

import math
from collections.abc import Callable

import pytest
import torch

from attnlab.attention.base import Mixer
from attnlab.attention.core import build_mask, softmax_attention
from attnlab.attention.mha import MHA
from attnlab.models.config import ModelConfig
from attnlab.models.decoder import DecoderLM
from attnlab.positional.registry import build_positional
from attnlab.positional.shaw import ShawRelative

pytestmark = pytest.mark.unit

DIMS: dict[str, int] = {"d_model": 32, "n_heads": 4, "head_dim": 8, "max_seq_len": 64}


def _shaw(max_relative: int = 4) -> ShawRelative:
    scheme = build_positional("shaw", **DIMS, max_relative=max_relative)
    assert isinstance(scheme, ShawRelative)
    return scheme


def test_shaw_is_registered_as_per_layer_bias():
    scheme = _shaw()
    assert scheme.name == "shaw" and scheme.kind == "bias" and scheme.per_layer
    assert scheme.w_k.shape == (4, 9, 8) and scheme.w_v.shape == (4, 9, 8)  # [H, 2k + 1, d]
    assert build_positional("shaw", **DIMS).max_relative == 16  # base-config default


def test_shaw_matches_naive_formula():
    # e_ij = q_i . (k_j + a^K_ij) / sqrt(d), z_i = sum_j alpha_ij (v_j + a^V_ij), with
    # a_ij = w[clip(j - i, -k, k)], written as a float64 loop. T = 13 exceeds the clip k = 4.
    torch.manual_seed(0)
    scheme = _shaw(max_relative=4).double()
    scheme.w_k.data.normal_(0, 1.0)
    scheme.w_v.data.normal_(0, 1.0)
    B, H, T, d, k_clip = 2, 4, 13, 8, 4
    q = torch.randn(B, H, T, d, dtype=torch.float64)
    k = torch.randn(B, H, T, d, dtype=torch.float64)
    v = torch.randn(B, H, T, d, dtype=torch.float64)
    pos = torch.arange(T)
    bias = scheme.score_bias(q, pos, pos)
    out, weights = softmax_attention(
        q, k, v, mask=build_mask(pos, pos), bias=bias, return_weights=True
    )
    extra = scheme.value_term(weights, pos, pos)
    assert bias is not None and extra is not None and isinstance(out, torch.Tensor)
    got = out + extra

    def edge(table: torch.Tensor, h: int, i: int, j: int) -> torch.Tensor:
        return table[h, max(-k_clip, min(k_clip, j - i)) + k_clip]

    want = torch.zeros(B, H, T, d, dtype=torch.float64)
    for b in range(B):
        for h in range(H):
            for i in range(T):
                e = torch.stack(
                    [
                        q[b, h, i] @ (k[b, h, j] + edge(scheme.w_k, h, i, j)) / math.sqrt(d)
                        for j in range(i + 1)
                    ]
                )
                alpha = torch.softmax(e, dim=0)
                want[b, h, i] = sum(
                    alpha[j] * (v[b, h, j] + edge(scheme.w_v, h, i, j)) for j in range(i + 1)
                )
    torch.testing.assert_close(got, want, atol=1e-12, rtol=0)


def test_shaw_offsets_beyond_the_clip_share_one_vector():
    scheme = _shaw(max_relative=4)
    scheme.w_k.data.normal_(0, 1.0)
    q = torch.randn(1, 4, 12, 8)
    pos = torch.arange(12)
    bias = scheme.score_bias(q, pos, pos)
    assert bias is not None
    # q_10 against keys 0..5 (distances 10..5, all clipped to -4): same vector, so bias is the
    # same for every such key.
    row = bias[0, :, 10, 0:6]
    torch.testing.assert_close(row, row[:, :1].expand_as(row))


def test_shaw_shapes_and_decode_positions():
    scheme = _shaw()
    q = torch.randn(2, 4, 1, 8)
    bias = scheme.score_bias(q, torch.tensor([9]), torch.arange(10))
    assert bias is not None and bias.shape == (2, 4, 1, 10)
    weights = torch.softmax(torch.randn(2, 4, 1, 10), dim=-1)
    extra = scheme.value_term(weights, torch.tensor([9]), torch.arange(10))
    assert extra is not None and extra.shape == (2, 4, 1, 8)


def test_shaw_tables_unique_per_layer():
    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=64,
        d_model=32,
        n_layers=2,
        n_heads=4,
        head_dim=8,
        max_seq_len=64,
        positional="shaw",
        positional_kwargs={"max_relative": 4},
    )
    model = DecoderLM(cfg)
    first, second = (b.mixer.pos for b in model.block_list)
    assert isinstance(first, ShawRelative) and isinstance(second, ShawRelative)
    assert first is not second
    assert first.w_k.data_ptr() != second.w_k.data_ptr()
    assert not torch.equal(first.w_k, second.w_k)  # and not merely copies of one init
    assert len([m for m in model.modules() if isinstance(m, ShawRelative)]) == 2


def test_shaw_gradients_reach_both_tables():
    scheme = _shaw()
    q = torch.randn(1, 4, 5, 8, requires_grad=True)
    pos = torch.arange(5)
    bias = scheme.score_bias(q, pos, pos)
    weights = torch.softmax(torch.randn(1, 4, 5, 5), dim=-1)
    extra = scheme.value_term(weights, pos, pos)
    assert bias is not None and extra is not None
    (bias.sum() + extra.sum()).backward()
    assert scheme.w_k.grad is not None and scheme.w_k.grad.abs().sum() > 0
    assert scheme.w_v.grad is not None and scheme.w_v.grad.abs().sum() > 0


@pytest.mark.parametrize("mixer_kind", ["mha", "gqa"])
def test_shaw_through_mixer_matches_naive_loop(make_mixer: Callable[..., Mixer], mixer_kind: str):
    # The full mixer: the key term enters the logits and the value term is added to the output.
    # N(0, 1) tables make both terms large, and T = 13 > max_relative = 4 exercises the clip. The
    # per-head loop is independent of the scheme's gather/scatter code. Tables are per query head,
    # so a grouped mixer must still use head h's own table with key/value head h // group.
    mixer = make_mixer(mixer_kind, "shaw")
    assert isinstance(mixer, MHA) and isinstance(mixer.pos, ShawRelative)
    mixer = mixer.double().eval()
    scheme = mixer.pos
    assert isinstance(scheme, ShawRelative)
    torch.manual_seed(5)
    scheme.max_relative = 4  # the fixture builds the default k = 16; shrink it so T = 13 clips
    scheme.w_k.data = torch.randn(4, 9, 8, dtype=torch.float64)
    scheme.w_v.data = torch.randn(4, 9, 8, dtype=torch.float64)
    T, d, H, k_clip = 13, 8, 4, 4
    group = H // mixer.n_kv_heads
    x = torch.randn(1, T, 32, dtype=torch.float64)
    q = (x @ mixer.W_q.weight.T).view(T, H, d)
    k = (x @ mixer.W_k.weight.T).view(T, mixer.n_kv_heads, d)
    v = (x @ mixer.W_v.weight.T).view(T, mixer.n_kv_heads, d)

    def edge(table: torch.Tensor, h: int, i: int, j: int) -> torch.Tensor:
        return table[h, max(-k_clip, min(k_clip, j - i)) + k_clip]

    out = torch.zeros(T, H, d, dtype=torch.float64)
    for h in range(H):
        g = h // group
        for i in range(T):
            e = torch.stack(
                [
                    q[i, h] @ (k[j, g] + edge(scheme.w_k, h, i, j)) / math.sqrt(d)
                    for j in range(i + 1)
                ]
            )
            alpha = torch.softmax(e, dim=0)
            out[i, h] = sum(alpha[j] * (v[j, g] + edge(scheme.w_v, h, i, j)) for j in range(i + 1))
    want = out.reshape(T, H * d) @ mixer.W_o.weight.T

    with torch.no_grad():
        full, _ = mixer(x, torch.arange(T))
        torch.testing.assert_close(full[0], want, atol=1e-12, rtol=0)
        # Cached decode, one token at a time, sees the same keys with the same offsets.
        cache = mixer.init_cache(1, x.device, torch.float64)
        steps = [mixer(x[:, t : t + 1], torch.tensor([t]), cache)[0] for t in range(T)]
    torch.testing.assert_close(torch.cat(steps, dim=1)[0], want, atol=1e-12, rtol=0)
