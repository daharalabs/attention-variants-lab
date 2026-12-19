"""Tests for decode throughput and measured cache bytes."""

from __future__ import annotations

import pytest
import torch

from _kwargs import MIXER_TEST_KWARGS, positional_for
from attnlab.attention.registry import mixer_class
from attnlab.eval.decode import decode_throughput, measured_cache_bytes
from attnlab.models.config import ModelConfig
from attnlab.models.decoder import DecoderLM

pytestmark = pytest.mark.unit


def _model(mixer_name: str = "mha") -> DecoderLM:
    cfg = ModelConfig(
        vocab_size=64,
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,  # only "gqa" follows it; it needs real grouping
        head_dim=8,
        max_seq_len=64,
        mixer=mixer_name,
        mixer_kwargs=dict(MIXER_TEST_KWARGS[mixer_name]),
        positional=positional_for(mixer_class(mixer_name)),
    )
    torch.manual_seed(0)
    return DecoderLM(cfg)


def test_measured_cache_bytes_equals_model_formula(mixer_name: str) -> None:
    model = _model(mixer_name)
    assert measured_cache_bytes(model, 17, dtype=torch.float32) == model.cache_bytes(
        17, torch.float32
    )


def test_measured_cache_bytes_scales_with_batch_and_dtype() -> None:
    model = _model()
    one = measured_cache_bytes(model, 9, dtype=torch.float32)
    assert measured_cache_bytes(model, 9, dtype=torch.float32, batch=3) == 3 * one
    model.to(torch.bfloat16)
    assert measured_cache_bytes(model, 9, dtype=torch.bfloat16) == one // 2


def test_measured_cache_bytes_restores_mode() -> None:
    model = _model()
    model.train()
    measured_cache_bytes(model, 5, dtype=torch.float32)
    assert model.training is True


@pytest.mark.parametrize("start_in_train_mode", [True, False])
def test_decode_throughput_positive_and_restores_mode(start_in_train_mode: bool) -> None:
    model = _model()
    model.train(start_in_train_mode)
    rate = decode_throughput(
        model, prompt_len=8, new_tokens=4, batch=2, device=torch.device("cpu"), warmup=1
    )
    assert rate > 0.0
    assert model.training is start_in_train_mode
    assert all(p.grad is None for p in model.parameters())


def test_decode_throughput_rejects_non_positive_new_tokens() -> None:
    with pytest.raises(ValueError, match="new_tokens"):
        decode_throughput(_model(), prompt_len=4, new_tokens=0, batch=1, device=torch.device("cpu"))
