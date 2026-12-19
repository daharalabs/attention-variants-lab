"""Tests for the shared softmax-attention module and its MHA / GQA / MQA subclasses."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable

import pytest
import torch

from attnlab.attention.base import Mixer, MixerConfig
from attnlab.attention.cache import KVCache
from attnlab.attention.mha import GQA, MHA, MQA, StandardMHA
from attnlab.attention.registry import build_mixer, mixer_class, mixer_names
from attnlab.positional.base import NoPE, PositionalScheme
from attnlab.positional.registry import build_positional

pytestmark = pytest.mark.unit

MakeMixer = Callable[..., Mixer]


def _mha(mixer: Mixer) -> MHA:
    assert isinstance(mixer, MHA)
    return mixer


def _naive_rope(vec: torch.Tensor, pos: int, base: float = 10000.0) -> torch.Tensor:
    """Rotate one head vector pair by pair with plain Python floats."""
    d = vec.shape[0]
    out = torch.empty_like(vec)
    for i in range(d // 2):
        angle = pos * base ** (-2 * i / d)
        c, s = math.cos(angle), math.sin(angle)
        out[2 * i] = vec[2 * i] * c - vec[2 * i + 1] * s
        out[2 * i + 1] = vec[2 * i] * s + vec[2 * i + 1] * c
    return out


def _naive_attention(mixer: MHA, x: torch.Tensor) -> torch.Tensor:
    """Independent per-head, per-query loop over the module's own weights (RoPE positions)."""
    cfg = mixer.cfg
    d, group = cfg.head_dim, cfg.n_heads // mixer.n_kv_heads
    B, T, _ = x.shape
    out = torch.zeros(B, T, cfg.n_heads * d, dtype=x.dtype)
    for b in range(B):
        for h in range(cfg.n_heads):
            hk = h // group
            wq = mixer.W_q.weight[h * d : (h + 1) * d]
            wk = mixer.W_k.weight[hk * d : (hk + 1) * d]
            wv = mixer.W_v.weight[hk * d : (hk + 1) * d]
            q = [_naive_rope(wq @ x[b, t], t) for t in range(T)]
            k = [_naive_rope(wk @ x[b, t], t) for t in range(T)]
            v = [wv @ x[b, t] for t in range(T)]
            for i in range(T):
                logits = torch.stack([(q[i] * k[j]).sum() / math.sqrt(d) for j in range(i + 1)])
                w = torch.softmax(logits, dim=0)
                out[b, i, h * d : (h + 1) * d] = sum(w[j] * v[j] for j in range(i + 1))
    return out @ mixer.W_o.weight.T


@pytest.mark.parametrize("name", ["mha", "gqa", "mqa"])
def test_mha_matches_naive_multihead(make_mixer: MakeMixer, name: str):
    mixer = make_mixer(name).double()
    assert isinstance(mixer, MHA)
    x = torch.randn(2, 6, 32, dtype=torch.float64)
    y, _ = mixer(x, torch.arange(6))
    torch.testing.assert_close(y, _naive_attention(mixer, x), atol=1e-10, rtol=0)


def test_gqa_groups_must_divide(tiny_mixer_cfg: MixerConfig):
    bad = dataclasses.replace(tiny_mixer_cfg, n_heads=4, n_kv_heads=3)
    pos = NoPE(d_model=32, n_heads=4, head_dim=8, max_seq_len=64)
    with pytest.raises(ValueError, match="n_heads"):
        build_mixer("gqa", bad, pos, 0)


def test_mha_ignores_cfg_n_kv_heads(make_mixer: MakeMixer):
    # The tiny config has n_kv_heads=2; only "gqa" follows it.
    mixers = {name: _mha(make_mixer(name)) for name in ("mha", "gqa", "mqa")}
    expected = {"mha": (32, 32), "gqa": (16, 32), "mqa": (8, 32)}
    for name, mixer in mixers.items():
        assert tuple(mixer.W_k.weight.shape) == expected[name]
        assert tuple(mixer.W_v.weight.shape) == expected[name]
        assert tuple(mixer.W_q.weight.shape) == (32, 32)
        assert tuple(mixer.W_o.weight.shape) == (32, 32)


def test_mha_with_odd_cfg_kv_heads_still_builds(tiny_mixer_cfg: MixerConfig):
    odd = dataclasses.replace(tiny_mixer_cfg, n_kv_heads=3)
    pos = NoPE(d_model=32, n_heads=4, head_dim=8, max_seq_len=64)
    assert _mha(build_mixer("mha", odd, pos, 0)).n_kv_heads == 4


def test_gqa_without_grouping_is_rejected_loudly(tiny_mixer_cfg: MixerConfig):
    # n_kv_heads == n_heads (also what an unset n_kv_heads resolves to) would silently
    # build the same model as "mha" under a GQA label.
    full = dataclasses.replace(tiny_mixer_cfg, n_kv_heads=4)
    pos = NoPE(d_model=32, n_heads=4, head_dim=8, max_seq_len=64)
    with pytest.raises(ValueError, match=r"n_kv_heads.*< n_heads.*'mha'"):
        build_mixer("gqa", full, pos, 0)


def test_default_rule_subclass_may_use_full_kv_heads(tiny_mixer_cfg: MixerConfig):
    # Every MHA-derived mixer inherits the default "cfg" rule and must work with
    # n_kv_heads == n_heads; only the registered GQA class demands grouping. The subclass is
    # built directly, so nothing is registered and mixer_names() is unaffected.
    class Derived(MHA):
        pass

    full = dataclasses.replace(tiny_mixer_cfg, n_kv_heads=4)
    pos = NoPE(d_model=32, n_heads=4, head_dim=8, max_seq_len=64)
    assert Derived(full, pos, 0).n_kv_heads == 4
    assert GQA.require_grouping and not MHA.require_grouping


def test_registered_names_and_classes():
    assert mixer_class("mha") is StandardMHA
    assert mixer_class("gqa") is GQA
    assert mixer_class("mqa") is MQA
    assert issubclass(StandardMHA, MHA)


@pytest.mark.parametrize(("name", "h_kv"), [("mha", 4), ("gqa", 2), ("mqa", 1)])
def test_cache_bytes_formula(make_mixer: MakeMixer, name: str, h_kv: int):
    mixer = make_mixer(name)
    # 2 (K and V) * H_kv * head_dim * T * B * bytes per element
    assert mixer.cache_bytes(10, torch.float32, batch=2) == 2 * h_kv * 8 * 10 * 2 * 4
    assert mixer.cache_bytes(10, torch.bfloat16) == 2 * h_kv * 8 * 10 * 1 * 2
    assert mixer.cache_bytes(0, torch.float32) == 0


def test_cache_stores_rotated_keys(make_mixer: MakeMixer):
    mixer = make_mixer("gqa")
    assert isinstance(mixer, MHA)
    x = torch.randn(1, 5, 32)
    positions = torch.arange(5)
    cache = mixer.init_cache(1, torch.device("cpu"), torch.float32)
    _, cache = mixer(x, positions, cache)
    assert isinstance(cache, KVCache) and cache.k is not None and cache.v is not None
    raw_k = mixer.W_k(x).view(1, 5, 2, 8).transpose(1, 2)
    torch.testing.assert_close(cache.k, mixer.pos.rotate(raw_k, positions))
    assert cache.length == 5 and cache.k.shape == (1, 2, 5, 8)


def test_no_cache_returns_none(make_mixer: MakeMixer):
    _, cache = make_mixer("mha")(torch.randn(1, 3, 32), torch.arange(3))
    assert cache is None


def test_forward_resets_aux_loss(make_mixer: MakeMixer):
    mixer = make_mixer("mha")
    mixer.aux_loss = torch.tensor(1.0)
    mixer(torch.randn(1, 3, 32), torch.arange(3))
    assert mixer.aux_loss is None


def _decode_stepwise(mixer: Mixer, x: torch.Tensor) -> torch.Tensor:
    cache = mixer.init_cache(x.shape[0], x.device, x.dtype)
    ys = []
    for t in range(x.shape[1]):
        y, cache = mixer(x[:, t : t + 1], torch.tensor([t]), cache)
        ys.append(y)
    return torch.cat(ys, dim=1)


def test_sink_logit_and_qk_norm_decode_matches_full(make_mixer: MakeMixer):
    mixer = make_mixer("gqa", sink_logit=True, qk_norm=True)
    assert isinstance(mixer, MHA)
    with torch.no_grad():
        mixer.sink_logit.normal_()  # type: ignore[union-attr]  # nonzero, so it matters
    x = torch.randn(2, 9, 32)
    full, _ = mixer(x, torch.arange(9))
    torch.testing.assert_close(_decode_stepwise(mixer, x), full, atol=1e-5, rtol=1e-4)


def test_sink_logit_changes_output_and_starts_at_zero(make_mixer: MakeMixer):
    plain = make_mixer("mha")
    sink = make_mixer("mha", sink_logit=True)
    assert isinstance(sink, MHA) and sink.sink_logit is not None
    assert sink.sink_logit.shape == (4,) and bool((sink.sink_logit == 0).all())
    sink.load_state_dict(plain.state_dict(), strict=False)
    x = torch.randn(1, 6, 32)
    with torch.no_grad():  # a zero logit still adds exp(0) = 1 to every denominator
        assert not torch.allclose(plain(x, torch.arange(6))[0], sink(x, torch.arange(6))[0])


def test_enable_qk_norm_adds_unit_gain_norms(make_mixer: MakeMixer):
    mixer = make_mixer("mha")
    assert isinstance(mixer, MHA)
    x = torch.randn(1, 6, 32)
    before, _ = mixer(x, torch.arange(6))
    mixer.enable_qk_norm()
    for norm in (mixer.q_norm, mixer.k_norm):
        assert norm is not None and norm.weight.shape == (8,)
        assert bool((norm.weight == 1).all())
    names = {n for n, _ in mixer.named_parameters()}
    assert {"q_norm.weight", "k_norm.weight"} <= names
    after, _ = mixer(x, torch.arange(6))
    assert not torch.allclose(before, after)


def test_qk_norm_normalises_before_rotation(make_mixer: MakeMixer):
    # With unit gains the per-head RMS of q and k is 1, so rotated keys in the cache have it too.
    mixer = make_mixer("mha", qk_norm=True)
    assert isinstance(mixer, MHA)
    cache = mixer.init_cache(1, torch.device("cpu"), torch.float32)
    _, cache = mixer(torch.randn(1, 4, 32) * 10, torch.arange(4), cache)
    assert isinstance(cache, KVCache) and cache.k is not None
    rms = cache.k.pow(2).mean(dim=-1).sqrt()
    torch.testing.assert_close(rms, torch.ones_like(rms), atol=1e-3, rtol=0)


def test_sdpa_matches_reference(make_mixer: MakeMixer):
    ref = make_mixer("gqa")
    fast = make_mixer("gqa", impl="sdpa")
    fast.load_state_dict(ref.state_dict())
    x = torch.randn(2, 11, 32)
    torch.testing.assert_close(
        fast(x, torch.arange(11))[0], ref(x, torch.arange(11))[0], atol=1e-5, rtol=1e-4
    )


class _BiasStub(PositionalScheme):
    """Unregistered "bias" scheme with a configurable bias and value term."""

    name = "bias-stub"
    kind = "bias"

    def __init__(self, bias_fn, value: float | None) -> None:
        super().__init__(d_model=32, n_heads=4, head_dim=8, max_seq_len=64)
        self._bias_fn = bias_fn
        self._value = value

    def score_bias(self, q, q_pos, k_pos):
        return self._bias_fn(q_pos, k_pos)

    def value_term(self, weights, q_pos, k_pos):
        if self._value is None:
            return None
        return torch.full((*weights.shape[:-1], 8), self._value)


def _zero_bias(q_pos: torch.Tensor, k_pos: torch.Tensor) -> torch.Tensor:
    return torch.zeros(len(q_pos), len(k_pos))


def _mha_with(pos: PositionalScheme, cfg: MixerConfig, ref: Mixer) -> MHA:
    mixer = build_mixer("mha", cfg, pos, 0)
    mixer.load_state_dict(ref.state_dict())
    assert isinstance(mixer, MHA)
    return mixer


def test_bias_scheme_adds_score_bias(tiny_mixer_cfg: MixerConfig, make_mixer: MakeMixer):
    # A very large bias on the diagonal makes every query attend (almost) only to itself, so
    # the output is W_o applied to that token's own value vector.
    ref = _mha(make_mixer("mha", "nope"))
    stub = _BiasStub(lambda qp, kp: 100.0 * (qp[:, None] == kp[None, :]).float(), None)
    mixer = _mha_with(stub, tiny_mixer_cfg, ref)
    x = torch.randn(1, 5, 32)
    y, _ = mixer(x, torch.arange(5))
    v = mixer.W_v(x)  # mha: H_kv = H, so the merged heads are exactly V
    torch.testing.assert_close(y, mixer.W_o(v), atol=1e-5, rtol=0)


def test_bias_scheme_adds_value_term(tiny_mixer_cfg: MixerConfig, make_mixer: MakeMixer):
    ref = _mha(make_mixer("mha", "nope"))
    mixer = _mha_with(_BiasStub(_zero_bias, 0.5), tiny_mixer_cfg, ref)
    x = torch.randn(1, 5, 32)
    plain, _ = ref(x, torch.arange(5))
    with_value, _ = mixer(x, torch.arange(5))
    # A constant 0.5 in every head and channel adds 0.5 * (row sums of W_o) to every output.
    torch.testing.assert_close(
        with_value - plain, (0.5 * ref.W_o.weight.sum(dim=1)).expand(1, 5, 32), atol=1e-5, rtol=0
    )


def test_unregistered_base_is_not_in_registry():
    assert "mha" in mixer_names() and MHA not in [mixer_class(n) for n in mixer_names()]


class _ReindexingMHA(MHA):
    """Throwaway (unregistered) subclass that re-indexes rotation positions."""

    def _rotation_positions(self, q_pos, k_pos, cache):
        return q_pos, k_pos


class _ReindexingUnrotatedMHA(_ReindexingMHA):
    cache_unrotated_keys = True


def _build_direct(cls: type[MHA], cfg: MixerConfig, scheme: str) -> MHA:
    pos = build_positional(scheme, d_model=32, n_heads=4, head_dim=8, max_seq_len=cfg.max_seq_len)
    return cls(cfg, pos, 0)


def test_rotation_positions_override_needs_unrotated_key_cache(tiny_mixer_cfg: MixerConfig):
    """Keys rotated before the cache and queries rotated at re-indexed positions would give
    silently wrong rotary scores, so building such a class is a TypeError."""
    with pytest.raises(TypeError, match="cache_unrotated_keys"):
        _build_direct(_ReindexingMHA, tiny_mixer_cfg, "rope")


def test_rotation_positions_override_is_fine_when_keys_are_cached_unrotated(
    tiny_mixer_cfg: MixerConfig,
):
    _build_direct(_ReindexingUnrotatedMHA, tiny_mixer_cfg, "rope")


@pytest.mark.parametrize("scheme", ["nope", "alibi"])
def test_rotation_positions_override_is_fine_without_rotary(
    tiny_mixer_cfg: MixerConfig, scheme: str
):
    """No rotation of keys happens, so there is nothing to get out of step."""
    _build_direct(_ReindexingMHA, tiny_mixer_cfg, scheme)


def test_default_rotation_positions_build_with_rotary(tiny_mixer_cfg: MixerConfig):
    class Plain(MHA):
        pass

    _build_direct(Plain, tiny_mixer_cfg, "rope")
