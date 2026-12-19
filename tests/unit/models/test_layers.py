"""Tests for RMSNorm, SwiGLU and Block."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from attnlab.models.config import LayerSpec, ModelConfig
from attnlab.models.layers import Block, RMSNorm, SwiGLU
from attnlab.positional.registry import build_positional

pytestmark = pytest.mark.unit


def test_rmsnorm_matches_formula() -> None:
    torch.manual_seed(0)
    norm = RMSNorm(16, eps=1e-6)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(16))
    x = torch.randn(3, 5, 16, dtype=torch.float64)
    norm = norm.double()
    expected = x / torch.sqrt((x**2).mean(dim=-1, keepdim=True) + 1e-6) * norm.weight
    torch.testing.assert_close(norm(x), expected, atol=1e-12, rtol=0)


def test_rmsnorm_has_gain_only() -> None:
    assert [n for n, _ in RMSNorm(8).named_parameters()] == ["weight"]


def test_rmsnorm_keeps_dtype_and_computes_in_float32() -> None:
    norm = RMSNorm(8).to(torch.bfloat16)
    x = torch.randn(2, 4, 8).to(torch.bfloat16)
    y = norm(x)
    assert y.dtype == torch.bfloat16
    reference = RMSNorm(8)(x.float())
    torch.testing.assert_close(y.float(), reference, atol=2e-2, rtol=2e-2)


def test_swiglu_matches_formula() -> None:
    torch.manual_seed(0)
    ffn = SwiGLU(12, 20)
    x = torch.randn(2, 3, 12)
    expected = (F.silu(x @ ffn.W_1.weight.T) * (x @ ffn.W_3.weight.T)) @ ffn.W_2.weight.T
    torch.testing.assert_close(ffn(x), expected, atol=1e-6, rtol=1e-5)


def test_block_is_pre_norm_residual() -> None:
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=16, d_model=32, n_layers=1, n_heads=4, head_dim=8)
    pos = build_positional("rope", d_model=32, n_heads=4, head_dim=8, max_seq_len=cfg.max_seq_len)
    block = Block(cfg, LayerSpec("mha", {}, "rope"), pos, 0)
    x = torch.randn(2, 6, 32)
    positions = torch.arange(6)
    y, cache = block(x, positions, None)
    assert cache is None
    mixed, _ = block.mixer(block.norm1(x), positions, None)
    h = x + mixed
    torch.testing.assert_close(y, h + block.ffn(block.norm2(h)), atol=1e-6, rtol=1e-5)
