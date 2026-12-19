"""Tests for the RoPE length-extension schemes and the ``extend_context`` transform."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
import torch

from _kwargs import MIXER_TEST_KWARGS, POSITIONAL_TEST_KWARGS
from attnlab.attention import mla as mla_module
from attnlab.attention.base import MixerConfig
from attnlab.attention.registry import build_mixer, mixer_class, mixer_names
from attnlab.models.config import ModelConfig
from attnlab.models.decoder import DecoderLM
from attnlab.positional.dynamic_ntk import DynamicNTK
from attnlab.positional.extend import extend_context
from attnlab.positional.ntk_aware import NTKAware
from attnlab.positional.pi import PositionInterpolation
from attnlab.positional.registry import build_positional
from attnlab.positional.rope import RoPE
from attnlab.positional.yarn import YaRN

pytestmark = pytest.mark.unit

DIMS: dict[str, int] = {"d_model": 32, "n_heads": 4, "head_dim": 8, "max_seq_len": 64}
CPU = torch.device("cpu")
SCHEMES = {
    "pi": "rope_pi",
    "ntk": "rope_ntk",
    "dynamic_ntk": "rope_dynamic_ntk",
    "yarn": "rope_yarn",
}


def _scheme(name: str, **kwargs: Any) -> RoPE:
    out = build_positional(name, **DIMS, **kwargs)
    assert isinstance(out, RoPE)
    return out


def _rope(base: float = 10000.0) -> RoPE:
    return _scheme("rope", base=base)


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
    }
    fields.update(overrides)
    return DecoderLM(ModelConfig(**fields)).eval()


@pytest.mark.parametrize("method", ["pi", "ntk", "dynamic_ntk", "yarn"])
def test_scale_one_reduces_to_rope(method: str):
    # (#5) At s = 1 every method must be plain RoPE, bit for bit, at a realistic width and over
    # the whole trained length (a rounding difference in the frequencies is multiplied by the
    # position, so a small head_dim and a short sequence cannot see it). Dynamic NTK only up to
    # original_len: above it the base grows even at scale 1 (s * l / L - (s - 1) = l / L).
    dims = {"d_model": 128, "n_heads": 2, "head_dim": 64, "max_seq_len": 4096}
    scheme = build_positional(SCHEMES[method], **dims, scale=1.0, original_len=4096)
    plain = build_positional("rope", **dims)
    assert isinstance(scheme, RoPE) and isinstance(plain, RoPE)
    x = torch.randn(1, 2, 4096, 64, generator=torch.Generator().manual_seed(0))
    positions = torch.arange(4096)
    torch.testing.assert_close(
        scheme.rotate(x, positions), plain.rotate(x, positions), atol=0, rtol=0
    )


def test_pi_position_scaling():
    # PI at position s * m equals RoPE at position m.
    s = 4
    pi = _scheme("rope_pi", scale=float(s), original_len=8)
    assert isinstance(pi, PositionInterpolation)
    x = torch.randn(1, 2, 5, 8, dtype=torch.float64)
    m = torch.tensor([0, 1, 3, 7, 11])
    torch.testing.assert_close(pi.rotate(x, m * s), _rope().rotate(x, m), atol=1e-12, rtol=0)


def test_ntk_lowest_frequency_divided_by_scale():
    # The base change b' = b * s ** (d / (d - 2)) slows the last pair by exactly s and leaves
    # the first (theta_0 = 1) alone.
    d, s = 16, 4.0
    ntk = _scheme("rope_ntk", scale=s, original_len=8)
    assert isinstance(ntk, NTKAware)
    got = ntk.inv_freq(d, CPU, torch.float64)
    plain = _rope().inv_freq(d, CPU, torch.float64)
    torch.testing.assert_close(got[-1], plain[-1] / s, atol=0, rtol=1e-12)
    assert got[0].item() == 1.0
    assert bool((got <= plain).all())


def test_ntk_rejects_a_rotary_width_below_four():
    ntk = _scheme("rope_ntk", scale=2.0, original_len=8)
    with pytest.raises(ValueError, match="at least 4"):
        ntk.inv_freq(2, CPU)


def test_dynamic_ntk_unchanged_below_original_len():
    dyn = _scheme("rope_dynamic_ntk", scale=2.0, original_len=16)
    assert isinstance(dyn, DynamicNTK)
    x = torch.randn(2, 3, 16, 8)
    positions = torch.arange(16)  # length 16 == original_len
    torch.testing.assert_close(dyn.rotate(x, positions), _rope().rotate(x, positions))
    assert dyn.effective_base(16, 8) == dyn.base


def test_dynamic_ntk_grows_with_length():
    dyn = _scheme("rope_dynamic_ntk", scale=2.0, original_len=16)
    assert isinstance(dyn, DynamicNTK)
    base_at = {n: dyn.effective_base(n, 8) for n in (16, 24, 32)}
    assert base_at[16] < base_at[24] < base_at[32]
    # Hugging Face form at l = 2L, s = 2: b * (2 * 2 - 1) ** (d / (d - 2)).
    assert base_at[32] == pytest.approx(10000.0 * 3.0 ** (8 / 6))


def test_dynamic_ntk_rotates_with_the_length_of_the_call():
    dyn = _scheme("rope_dynamic_ntk", scale=2.0, original_len=8)
    assert isinstance(dyn, DynamicNTK)
    x = torch.randn(1, 2, 3, 8, dtype=torch.float64)
    positions = torch.tensor([0, 1, 20])  # length 21 > original_len
    want = _rope(base=dyn.effective_base(21, 8)).rotate(x, positions)
    torch.testing.assert_close(dyn.rotate(x, positions), want, atol=1e-12, rtol=0)


def test_dynamic_ntk_cached_decode_is_inconsistent_by_design():
    # Keys are cached rotated, so a key written at length l keeps the base of l while later
    # queries use the base of the current length. Past original_len the cached decode therefore
    # differs from the full forward; within it, it is exact.
    def stepwise_vs_full(t: int) -> float:
        model = _model(
            positional="rope_dynamic_ntk",
            positional_kwargs={"scale": 2.0, "original_len": 8},
            init_std=0.1,  # larger weights so the logits are not tiny
        )
        idx = torch.randint(0, 64, (2, t), generator=torch.Generator().manual_seed(1))
        with torch.no_grad():
            full = model(idx).logits
            caches = model.init_caches(2, idx.device, torch.float32)
            steps = torch.cat([model(idx[:, i : i + 1], caches=caches).logits for i in range(t)], 1)
        return float((steps - full).abs().max())

    assert not DynamicNTK.exact_cached_decode
    assert stepwise_vs_full(13) > 1e-4
    assert stepwise_vs_full(8) < 1e-5


def test_yarn_ramp_regions():
    # (#5) r < alpha -> theta / s; r > beta -> theta; between: a linear blend. The expected
    # values come from a per-pair loop that follows the paper's formulas literally.
    d, s, big_l, base = 64, 8.0, 512, 10000.0
    yarn = _scheme("rope_yarn", scale=s, original_len=big_l)
    assert isinstance(yarn, YaRN)
    got = yarn.inv_freq(d, CPU, torch.float64)
    regions = set()
    for i in range(d // 2):
        theta = base ** (-2 * i / d)
        wavelength = 2 * math.pi / theta
        r = big_l / wavelength
        if r < 1.0:
            want, region = theta / s, "interpolated"
        elif r > 32.0:
            want, region = theta, "kept"
        else:
            gamma = (r - 1.0) / (32.0 - 1.0)
            want, region = (1 - gamma) * theta / s + gamma * theta, "blended"
        regions.add(region)
        assert got[i].item() == pytest.approx(want, rel=1e-12)
    assert regions == {"interpolated", "kept", "blended"}  # the test exercises all three


class _RampOnlyYaRN(YaRN):
    def mscale(self) -> float:
        return 1.0


def test_yarn_attention_temperature():
    # (#5) The logit q.k of YaRN divided by that of the same ramp without the temperature is
    # (0.1 ln s + 1) ** 2; for s = 8 the factor on q and k is about 1.2079.
    s = 8.0
    kwargs: dict[str, Any] = {"scale": s, "original_len": 16}
    yarn = _scheme("rope_yarn", **kwargs)
    ramp_only = _RampOnlyYaRN(**DIMS, **kwargs)
    q = torch.randn(1, 1, 4, 8, dtype=torch.float64)
    k = torch.randn(1, 1, 4, 8, dtype=torch.float64)
    m, n = torch.tensor([9, 5, 3, 12]), torch.tensor([2, 7, 3, 0])

    def logit(scheme: RoPE) -> torch.Tensor:
        return (scheme.rotate(q, m) * scheme.rotate(k, n)).sum(-1)

    ratio = logit(yarn) / logit(ramp_only)
    factor = 0.1 * math.log(s) + 1.0
    assert factor == pytest.approx(1.2079, abs=1e-4)
    torch.testing.assert_close(ratio, torch.full_like(ratio, factor**2), atol=1e-10, rtol=0)


def test_yarn_rejects_beta_not_above_alpha():
    with pytest.raises(ValueError, match="beta"):
        _scheme("rope_yarn", scale=2.0, original_len=8, alpha=4.0, beta=4.0)


@pytest.mark.parametrize("name", list(SCHEMES.values()))
def test_scale_below_one_is_rejected(name: str):
    with pytest.raises(ValueError, match="scale"):
        _scheme(name, scale=0.5, original_len=8)


@pytest.mark.parametrize("name", list(SCHEMES.values()))
def test_inv_freq_keeps_its_dtype_argument(name: str):
    scheme = _scheme(name, **POSITIONAL_TEST_KWARGS[name])
    assert scheme.inv_freq(8, CPU, torch.float64).dtype == torch.float64
    assert scheme.inv_freq(8, CPU).dtype == torch.float32


@pytest.mark.parametrize("method", ["pi", "ntk", "dynamic_ntk", "yarn"])
def test_extend_context_swaps_all_layers_and_roundtrips_checkpoint(method: str, tmp_path: Path):
    model = _model(n_layers=3)
    idx = torch.randint(0, 64, (2, 10), generator=torch.Generator().manual_seed(2))
    out = extend_context(model, method, scale=2.0, original_len=16)  # type: ignore[arg-type]
    assert out is model
    name = SCHEMES[method]
    assert {type(b.mixer.pos) for b in model.block_list} == {type(model.positionals[name])}
    assert all(b.mixer.pos.name == name for b in model.block_list)
    assert list(model.positionals) == [name]  # the plain RoPE is gone
    assert model.cfg.positional == name
    assert model.cfg.positional_kwargs == {"scale": 2.0, "original_len": 16, "base": 10000.0}
    assert model.cfg.max_seq_len == 32

    path = tmp_path / "extended.pt"
    torch.save({"model": model.state_dict(), "config": model.cfg.to_dict()}, path)
    blob = torch.load(path, weights_only=True)
    rebuilt = DecoderLM(ModelConfig.from_dict(blob["config"])).eval()
    rebuilt.load_state_dict(blob["model"])
    assert type(rebuilt.block_list[0].mixer.pos) is type(model.block_list[0].mixer.pos)
    with torch.no_grad():
        torch.testing.assert_close(rebuilt(idx).logits, model(idx).logits, atol=0, rtol=0)


def test_extend_context_keeps_base_and_forwards_extra_kwargs():
    model = _model(positional_kwargs={"base": 500.0})
    extend_context(model, "yarn", scale=4.0, original_len=8, alpha=2.0, beta=16.0)
    pos = model.block_list[0].mixer.pos
    assert isinstance(pos, YaRN)
    assert (pos.base, pos.alpha, pos.beta) == (500.0, 2.0, 16.0)
    assert model.cfg.positional_kwargs["base"] == 500.0


def test_extend_context_never_shrinks_max_seq_len():
    model = _model(max_seq_len=64)
    extend_context(model, "pi", scale=2.0, original_len=8)  # reach 16 < 64
    assert model.cfg.max_seq_len == 64


def test_extend_context_changes_the_output_past_the_trained_length():
    model = _model()
    idx = torch.randint(0, 64, (1, 12), generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        before = model(idx).logits
    extend_context(model, "pi", scale=2.0, original_len=16)
    with torch.no_grad():
        after = model(idx).logits
    assert not torch.allclose(before, after)


def test_extend_context_can_be_applied_again():
    model = _model()
    extend_context(model, "pi", scale=2.0, original_len=16)
    extend_context(model, "yarn", scale=4.0, original_len=16)
    assert all(b.mixer.pos.name == "rope_yarn" for b in model.block_list)


def test_extend_context_requires_a_rope_layer():
    with pytest.raises(ValueError, match="RoPE"):
        extend_context(_model(positional="alibi"), "pi", scale=2.0, original_len=8)


def test_extend_context_rejects_an_unknown_method():
    with pytest.raises(ValueError, match="unknown extension method"):
        extend_context(_model(), "bogus", scale=2.0, original_len=8)  # type: ignore[arg-type]


def test_extend_context_reaches_the_mla_decoupled_rotary_key():
    # MLA rotates only its small decoupled key through the model's scheme; the swap must reach it.
    model = _model(mixer="mla")
    idx = torch.randint(0, 64, (1, 12), generator=torch.Generator().manual_seed(4))
    with torch.no_grad():
        before = model(idx).logits
    extend_context(model, "ntk", scale=4.0, original_len=8)
    assert all(isinstance(b.mixer.pos, NTKAware) for b in model.block_list)
    with torch.no_grad():
        after = model(idx).logits
    assert bool(torch.isfinite(after).all()) and not torch.allclose(before, after)


def test_yarn_temperature_on_mla_scales_only_the_decoupled_rotary_term(
    monkeypatch: pytest.MonkeyPatch,
):
    # Pins a known limit: MLA rotates only q_r and k_r, so YaRN's temperature multiplies the
    # rotary part of the logit (q_r . k_r) by mscale ** 2 and leaves the content part
    # (q_c . k_c) alone. It is not the paper's whole-logit temperature there.
    seen: list[tuple[torch.Tensor, torch.Tensor]] = []
    real = mla_module.softmax_attention

    def spy(q: torch.Tensor, k: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        seen.append((q.detach(), k.detach()))
        return real(q, k, *args, **kwargs)

    monkeypatch.setattr(mla_module, "softmax_attention", spy)
    kwargs: dict[str, Any] = {"scale": 8.0, "original_len": 16}
    cfg = MixerConfig(d_model=32, n_heads=4, n_kv_heads=4, head_dim=8, n_layers=1, max_seq_len=64)
    x = torch.randn(1, 6, 32, generator=torch.Generator().manual_seed(0))
    positions = torch.arange(6)

    def parts(pos: RoPE) -> tuple[torch.Tensor, torch.Tensor]:
        torch.manual_seed(0)
        mixer = build_mixer("mla", cfg, pos, 0).eval()
        seen.clear()
        with torch.no_grad():
            mixer(x, positions)
        q, k = seen[0]
        d_h = cfg.head_dim
        content = q[..., :d_h] @ k[..., :d_h].transpose(-1, -2)
        rotary = q[..., d_h:] @ k[..., d_h:].transpose(-1, -2)
        return content, rotary

    yarn_content, yarn_rotary = parts(_scheme("rope_yarn", **kwargs))
    ramp_content, ramp_rotary = parts(_RampOnlyYaRN(**DIMS, **kwargs))
    factor = 0.1 * math.log(8.0) + 1.0
    torch.testing.assert_close(yarn_content, ramp_content, atol=0, rtol=0)
    torch.testing.assert_close(yarn_rotary, ramp_rotary * factor**2, atol=1e-6, rtol=1e-5)
    assert not torch.allclose(yarn_rotary, ramp_rotary)


ROTARY_MIXERS = [n for n in mixer_names() if "rotary" in mixer_class(n).accepts]


def _rotary_mixer_model(name: str, method: str, **overrides: Any) -> DecoderLM:
    """A model of mixer ``name``, wide enough in the head for ``method`` to be defined.

    A mixer that rotates a slice of the head (CSA's partial RoPE, ``rope_dim``) is too narrow
    for NTK-aware scaling at the test's ``head_dim`` of 8 (the slice is 2 wide; NTK needs a
    rotary width of at least 4), so that one case is built at ``head_dim`` 32 (a slice of 4).
    """
    fields: dict[str, Any] = {
        "mixer": name,
        "mixer_kwargs": MIXER_TEST_KWARGS[name],
        "n_kv_heads": 2,
        "init_std": 0.1,  # larger weights so the logits are not tiny
        **overrides,
    }
    model = _model(**fields)
    rope_width = getattr(model.block_list[0].mixer, "rope_dim", None)
    if method == "ntk" and rope_width is not None and rope_width < 4 and "head_dim" not in fields:
        return _model(**fields, head_dim=32)
    return model


@pytest.mark.parametrize("method", ["pi", "ntk", "yarn"])
@pytest.mark.parametrize("name", ROTARY_MIXERS)
def test_extended_rope_cached_decode_equals_full_forward_on_every_rotary_mixer(
    name: str, method: str
):
    # The positional contract runs every scheme inside plain mha and the mixer contract runs
    # every mixer with plain rope; this pairs them. T = 13 is past original_len = 8, so the
    # extension is active. (Dynamic NTK is left out: its decode differs from the full forward
    # by design, see test_dynamic_ntk_cached_decode_is_inconsistent_by_design.)
    model = _rotary_mixer_model(name, method)
    extend_context(model, method, scale=2.0, original_len=8)  # type: ignore[arg-type]
    idx = torch.randint(0, 64, (2, 13), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        full = model(idx).logits
        caches = model.init_caches(2, idx.device, torch.float32)
        steps = torch.cat([model(idx[:, i : i + 1], caches=caches).logits for i in range(13)], 1)
    assert bool(torch.isfinite(full).all())
    torch.testing.assert_close(steps, full, atol=1e-4, rtol=1e-4)


def test_csa_ntk_rejects_narrow_rotary_slice():
    # CSA rotates a slice of ``2 * max(1, head_dim // 16)`` dims: 2 at head_dim 8, below the
    # width of 4 that NTK-aware scaling needs. The error is clear (not a silent division by zero);
    # it surfaces at the first forward.
    model = _model(mixer="csa", mixer_kwargs=MIXER_TEST_KWARGS["csa"], n_kv_heads=2)
    extend_context(model, "ntk", scale=2.0, original_len=8)
    with pytest.raises(ValueError, match="rotary width"), torch.no_grad():
        model(torch.randint(0, 64, (1, 13)))
