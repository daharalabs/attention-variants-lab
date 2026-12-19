"""Tests for learned absolute position embeddings."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from attnlab.models.config import ModelConfig
from attnlab.models.decoder import DecoderLM
from attnlab.positional.learned import LearnedAbsolute
from attnlab.positional.registry import build_positional

pytestmark = pytest.mark.unit

DIMS: dict[str, int] = {"d_model": 32, "n_heads": 4, "head_dim": 8, "max_seq_len": 16}


def _learned() -> LearnedAbsolute:
    scheme = build_positional("learned", **DIMS)
    assert isinstance(scheme, LearnedAbsolute)
    return scheme


def test_learned_is_registered_as_additive():
    scheme = _learned()
    assert scheme.name == "learned" and scheme.kind == "additive"
    assert scheme.embedding_scale == 1.0
    assert isinstance(scheme.table, nn.Embedding)
    assert scheme.table.weight.shape == (16, 32)


def test_learned_init_std():
    torch.manual_seed(0)
    big = build_positional("learned", d_model=256, n_heads=4, head_dim=64, max_seq_len=256)
    assert isinstance(big, LearnedAbsolute)
    assert big.table.weight.std().item() == pytest.approx(0.02, rel=0.05)


def test_learned_embed_looks_up_rows():
    scheme = _learned()
    positions = torch.tensor([3, 0, 15, 3])
    torch.testing.assert_close(scheme.embed(positions), scheme.table.weight[positions])


def test_learned_raises_beyond_length():
    scheme = _learned()
    scheme.embed(torch.arange(16))  # the last valid position is fine
    with pytest.raises(ValueError, match="exceeds learned table length 16"):
        scheme.embed(torch.arange(17))


def test_learned_rejects_negative_positions():
    with pytest.raises(ValueError, match="negative"):
        _learned().embed(torch.tensor([-1, 0]))


def test_learned_model_decode_raises_past_length():
    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=64,
        d_model=32,
        n_layers=2,
        n_heads=4,
        head_dim=8,
        max_seq_len=16,
        positional="learned",
    )
    model = DecoderLM(cfg)
    prompt = torch.randint(0, 64, (1, 10))
    assert model.generate(prompt, 6).shape == (1, 16)  # positions 0..14 are all in the table
    with pytest.raises(ValueError, match="exceeds learned table length"):
        model.generate(prompt, 8)  # feeding back the 16th token needs position 16
