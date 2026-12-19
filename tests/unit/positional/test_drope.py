"""Tests for DroPE: ``drop_positional``, ``set_logit_scale``, ``apply_transforms`` and the MHA
``logit_scale`` option they rely on."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import pytest
import torch

from attnlab.attention.mha import MHA
from attnlab.models.config import ModelConfig
from attnlab.models.decoder import DecoderLM
from attnlab.positional.base import NoPE
from attnlab.positional.drope import drop_positional, set_logit_scale
from attnlab.positional.extend import apply_transforms
from attnlab.positional.rope import RoPE
from attnlab.positional.yarn import YaRN
from attnlab.train.checkpoint import load_checkpoint, save_checkpoint
from attnlab.train.config import DataConfig, OptimConfig, RunConfig, TrainConfig
from attnlab.train.optim import build_optimizer

pytestmark = pytest.mark.unit


def _model(**overrides: Any) -> DecoderLM:
    torch.manual_seed(0)
    fields: dict[str, Any] = {
        "vocab_size": 64,
        "d_model": 32,
        "n_layers": 2,
        "n_heads": 4,
        "head_dim": 8,
        "max_seq_len": 16,
        "mixer": "mha",
        "positional": "rope",
        "init_std": 0.1,  # larger weights so the logits are not tiny
    }
    fields.update(overrides)
    return DecoderLM(ModelConfig(**fields)).eval()


def _tokens(t: int = 12) -> torch.Tensor:
    return torch.randint(0, 64, (2, t), generator=torch.Generator().manual_seed(1))


def _logits(model: DecoderLM, idx: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return model(idx).logits


def _mhas(model: DecoderLM) -> list[MHA]:
    out = [b.mixer for b in model.block_list]
    assert all(isinstance(m, MHA) for m in out)
    return [m for m in out if isinstance(m, MHA)]


# --- drop_positional -----------------------------------------------------------------------


def test_drope_removes_all_rotary():
    model = _model()
    assert all(isinstance(b.mixer.pos, RoPE) for b in model.block_list)
    out = drop_positional(model)
    assert out is model
    for block in model.block_list:
        assert isinstance(block.mixer.pos, NoPE)
    assert list(model.positionals) == ["nope"]
    assert model.cfg.positional == "nope"
    assert model.cfg.positional_kwargs == {}  # RoPE's base must not be passed to NoPE


def test_drope_removes_extended_rope_too():
    model = _model(positional="rope_yarn", positional_kwargs={"scale": 2.0, "original_len": 8})
    assert isinstance(model.block_list[0].mixer.pos, YaRN)
    drop_positional(model)
    assert all(isinstance(b.mixer.pos, NoPE) for b in model.block_list)


def test_drope_output_equals_nope_model_with_same_weights():
    rope = _model()
    idx = _tokens()
    before = _logits(rope, idx)
    nope = _model(positional="nope")
    nope.load_state_dict(rope.state_dict())
    drop_positional(rope)
    after = _logits(rope, idx)
    torch.testing.assert_close(after, _logits(nope, idx), atol=0, rtol=0)
    assert not torch.allclose(before, after)  # removing the rotation does change the model


def test_drope_rebuilds_from_its_config():
    model = drop_positional(_model())
    rebuilt = DecoderLM(ModelConfig.from_dict(model.cfg.to_dict())).eval()
    rebuilt.load_state_dict(model.state_dict())
    idx = _tokens()
    torch.testing.assert_close(_logits(rebuilt, idx), _logits(model, idx), atol=0, rtol=0)


def test_drope_rejects_a_model_without_rotary_layers():
    with pytest.raises(ValueError, match="rotary"):
        drop_positional(_model(positional="nope"))


def test_drope_qk_norm_inserted_and_unit_gain():
    # RMSNorm with unit gain is not the identity map, so only the gains are asserted.
    model = _model()
    drop_positional(model, qk_norm=True)
    for mixer in _mhas(model):
        for norm in (mixer.q_norm, mixer.k_norm):
            assert norm is not None
            assert norm.weight.shape == (8,)
            assert bool((norm.weight == 1).all())
    assert model.cfg.mixer_kwargs["qk_norm"] is True
    rebuilt = DecoderLM(ModelConfig.from_dict(model.cfg.to_dict()))
    assert set(rebuilt.state_dict()) == set(model.state_dict())


def test_drope_without_qk_norm_leaves_the_mixers_unnormalised():
    model = drop_positional(_model())
    assert all(m.q_norm is None and m.k_norm is None for m in _mhas(model))
    assert "qk_norm" not in model.cfg.mixer_kwargs


def test_drope_qk_norm_needs_softmax_mixers_in_every_layer():
    model = _model(layers=["mha", "mla"], positional_kwargs={})
    with pytest.raises(ValueError, match="qk_norm"):
        drop_positional(model, qk_norm=True)
    assert isinstance(model.block_list[0].mixer.pos, RoPE)  # refused before changing anything
    assert model.cfg.positional == "rope"


def test_drope_handles_a_latent_attention_model_without_qk_norm():
    model = drop_positional(_model(mixer="mla"))
    assert all(isinstance(b.mixer.pos, NoPE) for b in model.block_list)


# --- logit scale -----------------------------------------------------------------------------


def test_logit_scale_one_is_identity():
    model = _model()
    idx = _tokens()
    before = _logits(model, idx)
    set_logit_scale(model, 1.0)
    torch.testing.assert_close(_logits(model, idx), before, atol=0, rtol=0)
    set_logit_scale(model, 1.5)
    assert not torch.allclose(_logits(model, idx), before)


def test_logit_scale_equals_scaling_the_queries():
    # An independent route to the same number: scores = (s q) . k / sqrt(d), so scaling the
    # query projection by s must give the same output as the option.
    a = _model(positional="nope")
    b = copy.deepcopy(a)
    set_logit_scale(a, 1.7)
    for mixer in _mhas(b):
        with torch.no_grad():
            mixer.W_q.weight.mul_(1.7)
    idx = _tokens()
    torch.testing.assert_close(_logits(a, idx), _logits(b, idx), atol=1e-5, rtol=1e-4)


def test_logit_scale_applies_to_every_softmax_layer_and_the_config():
    model = _model()
    set_logit_scale(model, 1.3)
    assert [m.logit_scale for m in _mhas(model)] == [1.3, 1.3]
    assert model.cfg.mixer_kwargs["logit_scale"] == 1.3


@pytest.mark.parametrize("bad", [0.0, -1.0, math.inf, math.nan])
def test_logit_scale_must_be_positive_and_finite(bad: float):
    with pytest.raises(ValueError, match="logit_scale"):
        set_logit_scale(_model(), bad)
    with pytest.raises(ValueError, match="logit_scale"):
        _model(mixer_kwargs={"logit_scale": bad})


def test_logit_scale_needs_softmax_mixers_in_every_layer():
    model = _model(layers=["mha", "mla"])
    with pytest.raises(ValueError, match="logit_scale"):
        set_logit_scale(model, 1.3)
    assert "logit_scale" not in model.cfg.mixer_kwargs


def test_logit_scale_survives_checkpoint_reload(tmp_path: Path):
    # set_logit_scale(model, 1.3) -> save -> rebuild from the saved config -> the mixers carry
    # logit_scale 1.3 (it is a plain attribute, not a weight, so only the config can restore it).
    model = drop_positional(_model(), qk_norm=True)
    set_logit_scale(model, 1.3)
    run = RunConfig(
        experiment="e",
        run="r",
        seed=0,
        model=model.cfg,
        data=DataConfig(data_dir="unused", seq_len=8, batch_size=2),
        optim=OptimConfig(),
        train=TrainConfig(max_steps=1, eval_every=1, eval_batches=1),
    )
    path = tmp_path / "final.pt"
    save_checkpoint(path, model=model, optimizer=build_optimizer(model, run.optim), step=1, cfg=run)

    blob = torch.load(path, map_location="cpu", weights_only=True)
    rebuilt = DecoderLM(ModelConfig.from_dict(blob["config"]["model"])).eval()
    load_checkpoint(path, model=rebuilt)
    assert [m.logit_scale for m in _mhas(rebuilt)] == [1.3, 1.3]
    idx = _tokens()
    torch.testing.assert_close(_logits(rebuilt, idx), _logits(model, idx), atol=0, rtol=0)


@pytest.mark.parametrize("impl", ["reference", "sdpa"])
def test_logit_scale_agrees_between_attention_paths(impl: str):
    ref = _model(positional="nope", mixer_kwargs={"logit_scale": 1.4})
    fast = _model(positional="nope", mixer_kwargs={"logit_scale": 1.4, "impl": impl})
    fast.load_state_dict(ref.state_dict())
    idx = _tokens()
    torch.testing.assert_close(_logits(fast, idx), _logits(ref, idx), atol=1e-5, rtol=1e-4)


# --- apply_transforms ------------------------------------------------------------------------


def test_apply_transforms_runs_specs_in_order():
    model = _model()
    specs = [
        {"name": "extend_context", "method": "yarn", "scale": 2.0, "original_len": 16},
        {"name": "drope", "qk_norm": True},
    ]
    kept = copy.deepcopy(specs)
    assert apply_transforms(model, specs) is model
    assert specs == kept  # the config's own list is not consumed
    assert model.cfg.max_seq_len == 32  # the extension ran first ...
    assert all(isinstance(b.mixer.pos, NoPE) for b in model.block_list)  # ... then DroPE
    assert all(m.q_norm is not None for m in _mhas(model))


def test_apply_transforms_extend_context_passes_extra_arguments():
    model = _model()
    apply_transforms(
        model,
        [{"name": "extend_context", "method": "yarn", "scale": 2.0, "original_len": 8, "beta": 16}],
    )
    pos = model.block_list[0].mixer.pos
    assert isinstance(pos, YaRN) and model.cfg.positional_kwargs["beta"] == 16


def test_apply_transforms_drope_defaults_to_no_qk_norm():
    model = apply_transforms(_model(), [{"name": "drope"}])
    assert all(m.q_norm is None for m in _mhas(model))


@pytest.mark.parametrize(
    ("spec", "match"),
    [
        ({"name": "bogus"}, "unknown transform 'bogus'"),
        ({"qk_norm": True}, "name"),
        ({"name": "drope", "qk_nrom": True}, "qk_nrom"),
        ({"name": "drope", "qk_norm": "yes"}, "qk_norm"),
        ({"name": "extend_context", "method": "yarn", "scale": 2.0}, "original_len"),
    ],
)
def test_apply_transforms_rejects_malformed_specs(spec: dict[str, Any], match: str):
    with pytest.raises(ValueError, match=match):
        apply_transforms(_model(), [spec])
