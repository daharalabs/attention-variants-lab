"""Tests for Shaw et al. relative position representations."""

from __future__ import annotations

import math

import pytest
import torch

from attnlab.attention.core import build_mask, softmax_attention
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
