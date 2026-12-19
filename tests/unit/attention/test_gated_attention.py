"""Tests for gated attention: the sigmoid output gate at position G1 (after SDPA, before W_o)."""

from __future__ import annotations

import math
from collections.abc import Callable

import pytest
import torch
from torch import Tensor, nn

from attnlab.attention.base import Mixer
from attnlab.attention.gated_attention import GatedAttention
from attnlab.attention.mha import MHA
from attnlab.attention.registry import mixer_class
from attnlab.models.config import ModelConfig
from attnlab.models.decoder import DecoderLM

pytestmark = pytest.mark.unit

MakeMixer = Callable[..., Mixer]


def _mha(mixer: Mixer) -> MHA:
    assert isinstance(mixer, MHA)
    return mixer


def _gate(mixer: MHA) -> nn.Linear:
    assert mixer.W_gate is not None
    return mixer.W_gate


def _run(mixer: MHA, x: Tensor) -> tuple[Tensor, Tensor]:
    """The mixer output and the merged-head tensor that enters ``W_o`` (captured by a hook)."""
    seen: list[Tensor] = []
    handle = mixer.W_o.register_forward_hook(lambda _m, args, _out: seen.append(args[0]))
    try:
        with torch.no_grad():
            y, _ = mixer(x, torch.arange(x.shape[1]))
    finally:
        handle.remove()
    return y, seen[0]


def _ungated_twin(make_mixer: MakeMixer, gated: MHA, positional: str | None = None) -> MHA:
    """A plain GQA mixer with the gated mixer's weights (everything but the gate)."""
    twin = _mha(make_mixer("gqa", positional))
    state = {k: v for k, v in gated.state_dict().items() if not k.startswith("W_gate")}
    twin.load_state_dict(state)
    return twin


def test_registered_as_mha_subclass_with_the_gate_on():
    cls = mixer_class("gated_attention")
    assert cls is GatedAttention
    assert issubclass(cls, MHA)


def test_gate_is_off_by_default(make_mixer: MakeMixer):
    plain = _mha(make_mixer("gqa"))
    assert plain.W_gate is None
    assert not any("gate" in name for name in plain.state_dict())


def test_zero_gate_weights_halve_output(make_mixer: MakeMixer):
    """W_theta = 0 gives sigmoid(0) = 0.5 everywhere, so the output is half the ungated one."""
    gated = _mha(make_mixer("gated_attention"))
    nn.init.zeros_(_gate(gated).weight)
    plain = _ungated_twin(make_mixer, gated)
    x = torch.randn(2, 13, 32)
    y_gated, merged_gated = _run(gated, x)
    y_plain, merged_plain = _run(plain, x)
    torch.testing.assert_close(merged_gated, 0.5 * merged_plain, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(y_gated, 0.5 * y_plain, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("positional", ["rope", "alibi"])
def test_gate_matches_formula(make_mixer: MakeMixer, positional: str):
    """Y' = Y * sigmoid(X W_theta) on the merged head outputs, X being the mixer input."""
    gated = _mha(make_mixer("gated_attention", positional))
    plain = _ungated_twin(make_mixer, gated, positional)
    x = torch.randn(2, 13, 32)
    y_gated, _ = _run(gated, x)
    _, merged = _run(plain, x)
    gate = torch.sigmoid(x @ _gate(gated).weight.T)
    expected = merged * gate @ gated.W_o.weight.T
    torch.testing.assert_close(y_gated, expected, atol=1e-6, rtol=1e-6)


def test_gate_is_head_specific_elementwise(make_mixer: MakeMixer):
    gated = _mha(make_mixer("gated_attention"))
    cfg = gated.cfg
    d = cfg.head_dim
    weight = _gate(gated).weight
    assert weight.shape == (cfg.n_heads * d, cfg.d_model)  # one gate per head and channel
    assert _gate(gated).bias is None

    # Changing the gate rows of head 1 alone changes the merged output of head 1 alone.
    x = torch.randn(1, 13, 32)
    _, before = _run(gated, x)
    with torch.no_grad():
        weight[1 * d : 2 * d] += torch.randn(d, cfg.d_model)
    _, after = _run(gated, x)
    changed = (before - after).abs().amax(dim=(0, 1)).view(cfg.n_heads, d)
    assert changed[1].min() > 1e-4  # every channel of head 1 moved (elementwise gate)
    assert changed[[0, 2, 3]].max() == 0.0  # no other head did


def test_gate_depends_on_the_input_at_each_position(make_mixer: MakeMixer):
    """Through the mixer: the gate is a function of the token's own hidden state.

    The attention output is held fixed by giving every token the same values and the same
    keys, so the merged tensor (what enters ``W_o``) can only vary across positions through the
    gate. If ``forward`` used a per-head constant, the positions would come out identical.
    """
    gated = _mha(make_mixer("gated_attention"))
    with torch.no_grad():
        gated.W_k.weight.zero_()  # equal scores: attention averages the visible values
        gated.W_v.weight.zero_()
        gated.W_v.weight[:, 0] = 1.0  # values depend on channel 0 of x only
    x = torch.randn(1, 13, 32)
    x[:, :, 0] = 1.0  # same value for every token
    _, merged = _run(gated, x)
    # Same values everywhere, so ungated heads are identical at every position ...
    plain = _ungated_twin(make_mixer, gated)
    _, merged_plain = _run(plain, x)
    torch.testing.assert_close(merged_plain, merged_plain[:, :1].expand_as(merged_plain))
    # ... and the gated output still varies across positions, because x does.
    assert merged.std(dim=1).min() > 1e-4

    # A change to one token's hidden state moves that token's gated output only
    # (causal-safe: the last token is edited, so no later token exists to be affected).
    x2 = x.clone()
    x2[:, -1, 1:] += torch.randn(31)
    _, merged2 = _run(gated, x2)
    assert (merged2[:, -1] - merged[:, -1]).abs().max() > 1e-4
    torch.testing.assert_close(merged2[:, :-1], merged[:, :-1])


def test_cache_bytes_equal_the_ungated_mixer(make_mixer: MakeMixer):
    gated = make_mixer("gated_attention")
    plain = make_mixer("gqa")
    assert gated.cache_bytes(64, torch.float32) == plain.cache_bytes(64, torch.float32)


def test_sdpa_impl_matches_reference(make_mixer: MakeMixer):
    ref = _mha(make_mixer("gated_attention"))
    fast = _mha(make_mixer("gated_attention", impl="sdpa"))
    fast.load_state_dict(ref.state_dict())
    x = torch.randn(2, 13, 32)
    torch.testing.assert_close(_run(fast, x)[0], _run(ref, x)[0], atol=1e-5, rtol=1e-5)


def test_gate_is_computed_in_float32_and_cast_back(make_mixer: MakeMixer):
    """In bf16 the gate is the float32 sigmoid rounded once; in float32 nothing changes."""
    gated = _mha(make_mixer("gated_attention"))
    x = torch.randn(2, 13, 32)
    _, merged32 = _run(gated, x)
    _, merged_plain = _run(_ungated_twin(make_mixer, gated), x)
    gate = torch.sigmoid(x @ _gate(gated).weight.T)
    torch.testing.assert_close(merged32, merged_plain * gate, atol=1e-6, rtol=1e-6)

    gated16 = _mha(make_mixer("gated_attention")).to(torch.bfloat16)
    gated16.load_state_dict(gated.state_dict())
    plain16 = _ungated_twin(make_mixer, gated16).to(torch.bfloat16)
    x16 = x.to(torch.bfloat16)
    _, merged16 = _run(gated16, x16)
    _, merged_plain16 = _run(plain16, x16)
    assert merged16.dtype == torch.bfloat16
    rounded_once = torch.sigmoid(_gate(gated16)(x16).float()).to(torch.bfloat16)
    torch.testing.assert_close(merged16, merged_plain16 * rounded_once, atol=0, rtol=0)


def test_decoder_init_redraws_the_gate_and_keeps_w_o_scaling() -> None:
    """DecoderLM._init_weights draws W_gate from N(0, init_std) like every other matrix.

    W_o keeps its residual scaling (init_std / sqrt(2 * n_layers)); the gate is not scaled.
    """
    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=64,
        d_model=256,
        n_layers=2,
        n_heads=4,
        head_dim=64,
        n_kv_heads=4,
        max_seq_len=64,
        mixer="gated_attention",
        init_std=0.5,  # far from Kaiming-uniform's std of 1/sqrt(3 * 256) = 0.036
    )
    model = DecoderLM(cfg)
    residual = 0.5 / math.sqrt(2 * 2)
    for block in model.block_list:
        mixer = _mha(block.mixer)
        assert _gate(mixer).weight.std().item() == pytest.approx(0.5, rel=0.05)
        assert _gate(mixer).weight.mean().abs().item() < 0.01
        assert mixer.W_o.weight.std().item() == pytest.approx(residual, rel=0.05)
        assert mixer.W_q.weight.std().item() == pytest.approx(0.5, rel=0.05)
