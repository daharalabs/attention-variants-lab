"""Contract for the options every MHA-derived mixer inherits (today ``logit_scale``).

The mixer list comes from the registry (every registered subclass of
:class:`~attnlab.attention.mha.MHA`), so a softmax mixer added later is covered without new
test code. The failure this guards against: a subclass whose constructor does not forward the
base class's options, so ``set_logit_scale`` works on a live model but the config it writes
cannot rebuild it.
"""

from __future__ import annotations

import copy

import pytest
import torch

from _kwargs import MIXER_TEST_KWARGS, positional_for
from attnlab.attention.base import MixerConfig
from attnlab.attention.mha import MHA
from attnlab.attention.registry import build_mixer, mixer_class, mixer_names
from attnlab.attention.topk import TopK
from attnlab.models.config import ModelConfig
from attnlab.models.decoder import DecoderLM
from attnlab.positional.base import PositionalScheme
from attnlab.positional.drope import set_logit_scale
from attnlab.positional.registry import build_positional

pytestmark = pytest.mark.unit

MHA_MIXERS = [n for n in mixer_names() if issubclass(mixer_class(n), MHA)]
SCALE = 1.7


def _cfg(name: str, **mixer_kwargs: float) -> ModelConfig:
    return ModelConfig(
        vocab_size=64,
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        head_dim=8,
        max_seq_len=64,
        mixer=name,
        mixer_kwargs={**MIXER_TEST_KWARGS[name], **mixer_kwargs},
        positional=positional_for(mixer_class(name)),
        init_std=0.1,  # larger weights so the logits are not tiny
    )


def _tokens() -> torch.Tensor:
    return torch.randint(0, 64, (2, 13), generator=torch.Generator().manual_seed(1))


def _logits(model: DecoderLM) -> torch.Tensor:
    with torch.no_grad():
        return model(_tokens()).logits


def test_the_registry_has_mha_subclasses_to_check():
    assert {"mha", "sliding_window", "streaming_sink", "topk"} <= set(MHA_MIXERS)


@pytest.mark.parametrize("name", MHA_MIXERS)
def test_logit_scale_equals_scaling_w_q(name: str):
    # An independent route: scores = (s q) . k / sqrt(d), so building with logit_scale=s must
    # equal the same weights with W_q multiplied by s.
    torch.manual_seed(0)
    plain = DecoderLM(_cfg(name)).eval()
    scaled = DecoderLM(_cfg(name, logit_scale=SCALE)).eval()
    scaled.load_state_dict(plain.state_dict())
    for block in plain.block_list:
        assert isinstance(block.mixer, MHA)
        with torch.no_grad():
            block.mixer.W_q.weight.mul_(SCALE)
    torch.testing.assert_close(_logits(scaled), _logits(plain), atol=1e-5, rtol=1e-4)
    assert not torch.allclose(_logits(scaled), _logits(DecoderLM(_cfg(name)).eval()))


@pytest.mark.parametrize("name", MHA_MIXERS)
def test_set_logit_scale_survives_a_config_rebuild(name: str):
    torch.manual_seed(0)
    model = DecoderLM(_cfg(name)).eval()
    set_logit_scale(model, SCALE)
    rebuilt = DecoderLM(copy.deepcopy(model.cfg)).eval()  # the path a checkpoint takes
    rebuilt.load_state_dict(model.state_dict())
    for block in rebuilt.block_list:
        assert isinstance(block.mixer, MHA) and block.mixer.logit_scale == SCALE
    torch.testing.assert_close(_logits(rebuilt), _logits(model), atol=0, rtol=0)


def _alibi() -> PositionalScheme:
    return build_positional("alibi", d_model=32, n_heads=4, head_dim=8, max_seq_len=64)


@pytest.mark.parametrize("scale", [0.25, 1.0, 4.0])
def test_topk_selects_the_top_k_of_the_logits_it_softmaxes(scale: float):
    # With a score bias the ranking depends on the logit scale: the selection must rank
    # scale * (q . k / sqrt(d)) + bias, the logits softmax_attention actually uses.
    torch.manual_seed(0)
    cfg = MixerConfig(d_model=32, n_heads=4, n_kv_heads=2, head_dim=8, n_layers=2, max_seq_len=64)
    pos = _alibi()
    mixer = build_mixer("topk", cfg, pos, 0, k=3, logit_scale=scale)
    assert isinstance(mixer, TopK)
    t = 24
    q = torch.randn(1, 4, t, 8)
    keys = torch.randn(1, 2, t, 8)
    positions = torch.arange(t)
    bias = pos.score_bias(q, positions, positions)
    assert bias is not None
    causal = positions[None, :] <= positions[:, None]
    got = mixer._refine_mask(q, keys, bias, causal)

    logits = scale * (q @ keys.repeat_interleave(2, dim=1).transpose(-1, -2)) * 8**-0.5 + bias
    logits = logits.masked_fill(~causal, float("-inf"))
    top = logits.topk(3, dim=-1).indices
    want = torch.zeros_like(logits, dtype=torch.bool).scatter_(-1, top, True) & causal
    assert torch.equal(got, want)
