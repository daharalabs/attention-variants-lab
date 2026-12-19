"""Head-count validation of the model and mixer configs."""

from __future__ import annotations

import pytest

from attnlab.attention.base import MixerConfig
from attnlab.models.config import ModelConfig

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("n_heads", [0, -1])
def test_model_config_rejects_non_positive_n_heads(n_heads):
    with pytest.raises(ValueError, match="n_heads"):
        ModelConfig(n_heads=n_heads)


@pytest.mark.parametrize("n_kv_heads", [0, -2])
def test_model_config_rejects_non_positive_n_kv_heads(n_kv_heads):
    with pytest.raises(ValueError, match="n_kv_heads"):
        ModelConfig(n_kv_heads=n_kv_heads)


def test_model_config_accepts_unset_and_positive_kv_heads():
    assert ModelConfig().resolved_n_kv_heads() == ModelConfig().n_heads
    assert ModelConfig(n_kv_heads=3).resolved_n_kv_heads() == 3


def test_model_config_from_dict_validates_too():
    data = ModelConfig().to_dict()
    data["n_heads"] = 0
    with pytest.raises(ValueError, match="n_heads"):
        ModelConfig.from_dict(data)


@pytest.mark.parametrize("field", ["n_heads", "n_kv_heads"])
def test_mixer_config_rejects_zero_heads(field):
    shapes = {
        "d_model": 32,
        "n_heads": 4,
        "n_kv_heads": 2,
        "head_dim": 8,
        "n_layers": 2,
        "max_seq_len": 64,
    }
    shapes[field] = 0
    with pytest.raises(ValueError, match=field):
        MixerConfig(**shapes)
