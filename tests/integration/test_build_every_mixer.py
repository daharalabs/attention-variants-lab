"""Every registered mixer builds into a model and runs end to end."""

from __future__ import annotations

import pytest
import torch

from _kwargs import MIXER_TEST_KWARGS, positional_for
from attnlab.attention.registry import mixer_class
from attnlab.models.config import ModelConfig
from attnlab.models.decoder import DecoderLM

pytestmark = pytest.mark.integration


def test_config_builds_and_runs(mixer_name: str) -> None:
    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=64,
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        head_dim=8,
        max_seq_len=64,
        mixer=mixer_name,
        mixer_kwargs=MIXER_TEST_KWARGS[mixer_name],
        positional=positional_for(mixer_class(mixer_name)),
    )
    model = DecoderLM(cfg)
    logits = model(torch.randint(0, 64, (2, 9))).logits
    assert logits.shape == (2, 9, 64)
    assert torch.isfinite(logits).all()
