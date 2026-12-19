"""Tests for differential attention: two softmax maps, a per-head norm and (1 - lambda_init)."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable

import pytest
import torch
from torch import Tensor

from attnlab.attention.base import Mixer, MixerConfig
from attnlab.attention.cache import KVCache
from attnlab.attention.differential import DifferentialAttention
from attnlab.attention.mha import MHA
from attnlab.attention.registry import build_mixer, mixer_class
from attnlab.positional.registry import build_positional

pytestmark = pytest.mark.unit

MakeMixer = Callable[..., Mixer]

CFG = MixerConfig(d_model=32, n_heads=4, n_kv_heads=2, head_dim=8, n_layers=3, max_seq_len=64)


def _diff(mixer: Mixer) -> DifferentialAttention:
    assert isinstance(mixer, DifferentialAttention)
    return mixer


def _build(name: str, cfg: MixerConfig, layer_idx: int = 0, positional: str = "nope") -> Mixer:
    torch.manual_seed(0)
    pos = build_positional(
        positional,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        head_dim=cfg.head_dim,
        max_seq_len=cfg.max_seq_len,
    )
    return build_mixer(name, cfg, pos, layer_idx)


def _lam(m: DifferentialAttention) -> Tensor:
    """Eq. 2 written out from the four learnable vectors."""
    q1, k1, q2, k2 = (p.detach() for p in (m.lambda_q1, m.lambda_k1, m.lambda_q2, m.lambda_k2))
    return torch.exp((q1 * k1).sum()) - torch.exp((q2 * k2).sum()) + m.lambda_init


def _eps(m: DifferentialAttention) -> float:
    assert m.head_norm.eps is not None
    return m.head_norm.eps


def _naive(m: DifferentialAttention, x: Tensor, positions: Tensor) -> Tensor:
    """Eq. 1 to 3 head by head, from the module's weights, with explicit loops.

    Independent of ``softmax_attention`` and of the MHA forward. The weight layout read here
    is the documented one: ``W_q`` rows are ``[Q1 of all h heads | Q2 of all h heads]``, ``W_k``
    rows ``[K1 of the h_kv groups | K2 of them]``, ``W_v`` rows ``[first half of V per group |
    second half per group]``.
    """
    B, T, _ = x.shape
    d = m.cfg.head_dim
    h = m.cfg.n_heads // 2
    h_kv = m.n_kv_heads // 2
    q = (x @ m.W_q.weight.T).view(B, T, 2, h, d)
    k = (x @ m.W_k.weight.T).view(B, T, 2, h_kv, d)
    v = (x @ m.W_v.weight.T).view(B, T, 2, h_kv, d)

    def rot(t: Tensor) -> Tensor:  # [B, T, d] -> [B, T, d]
        return m.pos.rotate(t[:, None], positions)[:, 0]

    causal = torch.tril(torch.ones(T, T, dtype=torch.bool))
    lam = _lam(m)
    heads = []
    for i in range(h):
        g = i // (h // h_kv)
        maps = []
        for w in range(2):  # the two softmax maps: (Q1, K1) and (Q2, K2)
            scores = rot(q[:, :, w, i]) @ rot(k[:, :, w, g]).transpose(-1, -2) / math.sqrt(d)
            maps.append(torch.softmax(scores.masked_fill(~causal, float("-inf")), dim=-1))
        value = torch.cat([v[:, :, 0, g], v[:, :, 1, g]], dim=-1)  # width 2d
        head = (maps[0] - lam * maps[1]) @ value
        normed = head * torch.rsqrt(head.pow(2).mean(-1, keepdim=True) + _eps(m))
        heads.append((1 - m.lambda_init) * normed * m.head_norm.weight)
    return torch.cat(heads, dim=-1) @ m.W_o.weight.T


def test_registered_as_mha_subclass():
    cls = mixer_class("diff")
    assert cls is DifferentialAttention
    assert issubclass(cls, MHA)
    assert cls.cache_kind == "kv"
    assert cls.accepts == {"none", "rotary"}


def test_lambda_init_schedule():
    """l = layer_idx + 1: l=1 gives 0.2, l=2 gives 0.8 - 0.6 e^-0.3, and it rises toward 0.8."""
    inits = [_diff(_build("diff", CFG, layer_idx=i)).lambda_init for i in range(3)]
    assert inits[0] == pytest.approx(0.2)
    assert inits[1] == pytest.approx(0.8 - 0.6 * math.exp(-0.3))
    assert inits[2] == pytest.approx(0.8 - 0.6 * math.exp(-0.6))
    assert inits == sorted(inits) and inits[-1] < 0.8


def test_lambda_at_initialisation_is_close_to_lambda_init():
    """The exp terms start near 1 and cancel, so lambda starts at lambda_init plus a little."""
    for i in range(3):
        m = _diff(_build("diff", CFG, layer_idx=i))
        assert float(_lam(m)) == pytest.approx(m.lambda_init, abs=0.1)


@pytest.mark.parametrize("positional", ["nope", "rope"])
@pytest.mark.parametrize(
    ("n_heads", "n_kv_heads"),
    [(4, 2), (4, 1), (8, 2)],  # (8, 2): h = 4 heads, h_kv = 2 groups of size 2
)
def test_matches_eq_1_to_3(positional: str, n_heads: int, n_kv_heads: int):
    """The module equals Eq. 1 to 3 in float64, with and without grouped key/value heads."""
    cfg = dataclasses.replace(
        CFG, n_heads=n_heads, n_kv_heads=n_kv_heads, d_model=n_heads * CFG.head_dim
    )
    m = _diff(_build("diff", cfg, layer_idx=1, positional=positional)).double()
    with torch.no_grad():
        for p in (m.lambda_q1, m.lambda_k1, m.lambda_q2, m.lambda_k2):
            p.normal_(0.0, 0.5)  # lambda far from lambda_init, so the formula is really tested
        m.head_norm.weight.normal_(1.0, 0.3)
        x = torch.randn(2, 13, cfg.d_model, dtype=torch.float64)
        positions = torch.arange(13)
        y, _ = m(x, positions)
        expected = _naive(m, x, positions)
    torch.testing.assert_close(y, expected, atol=1e-10, rtol=1e-10)


def test_lambda_zero_is_single_map_attention():
    """Equal lambda vectors and lambda_init = 0 give lambda = 0: head = norm(softmax(Q1 K1) V)."""
    m = _diff(_build("diff", CFG)).double()
    with torch.no_grad():
        m.lambda_q2.copy_(m.lambda_q1)
        m.lambda_k2.copy_(m.lambda_k1)
    m.lambda_init = 0.0
    x = torch.randn(1, 13, 32, dtype=torch.float64)
    positions = torch.arange(13)
    assert float(_lam(m)) == 0.0
    with torch.no_grad():
        y, _ = m(x, positions)

        d, h = m.cfg.head_dim, m.cfg.n_heads // 2
        q1 = (x @ m.W_q.weight.T).view(1, 13, 2, h, d)[:, :, 0]  # [1, T, h, d]
        k1 = (x @ m.W_k.weight.T).view(1, 13, 2, h, d)[:, :, 0]
        v = (x @ m.W_v.weight.T).view(1, 13, 2, h, d)
        value = torch.cat([v[:, :, 0], v[:, :, 1]], dim=-1)  # [1, T, h, 2d]
        scores = torch.einsum("bihd,bjhd->bhij", q1, k1) / math.sqrt(d)
        scores = scores.masked_fill(~torch.tril(torch.ones(13, 13, dtype=torch.bool)), -torch.inf)
        head = torch.einsum("bhij,bjhe->bihe", torch.softmax(scores, dim=-1), value)
        head = head * torch.rsqrt(head.pow(2).mean(-1, keepdim=True) + _eps(m))
        expected = (head * m.head_norm.weight).reshape(1, 13, -1) @ m.W_o.weight.T
    torch.testing.assert_close(y, expected, atol=1e-10, rtol=1e-10)


def test_output_scale_is_one_minus_lambda_init():
    """Changing lambda_init while holding lambda fixed rescales the output by (1 - lambda_init).

    The per-head norm removes any scale before the multiplier, so only the multiplier is left.
    """
    m = _diff(_build("diff", CFG)).double()
    x = torch.randn(1, 13, 32, dtype=torch.float64)
    target, d = 0.6, CFG.head_dim

    def output_with(lambda_init: float) -> Tensor:
        m.lambda_init = lambda_init
        with torch.no_grad():
            # exp(c d) - exp(0) + lambda_init == target, so lambda is the same for every call.
            m.lambda_q1.fill_(math.log(1 + target - lambda_init) / d)
            m.lambda_k1.fill_(1.0)
            m.lambda_q2.zero_()
            m.lambda_k2.zero_()
            assert float(_lam(m)) == pytest.approx(target)
            return m(x, torch.arange(13))[0]

    y_low, y_high = output_with(0.2), output_with(0.5)
    torch.testing.assert_close(y_low * (1 - 0.5), y_high * (1 - 0.2), atol=1e-10, rtol=1e-10)


def test_param_count_matches_mha_up_to_lambda_and_norms():
    """Built with n_kv_heads = n_heads // 2, the projections have exactly MHA's parameters.

    What is left over is the 4 * head_dim lambda parameters and the per-head norm gains,
    both found by parameter name.
    """
    cfg = dataclasses.replace(CFG, n_kv_heads=CFG.n_heads // 2)
    diff = _build("diff", cfg)
    mha = _build("mha", cfg)

    def count(module: torch.nn.Module) -> int:
        return sum(p.numel() for p in module.parameters())

    named = dict(diff.named_parameters())
    lambdas = sum(p.numel() for n, p in named.items() if n.startswith("lambda_"))
    norms = sum(p.numel() for n, p in named.items() if "norm" in n)
    assert lambdas == 4 * cfg.head_dim
    assert norms == 2 * cfg.head_dim  # one gain over the 2d channels of a head, shared by heads
    extras = lambdas + norms
    assert extras > 0
    assert count(diff) - extras == count(mha)
    # The four projections match one by one, not only in total.
    for name in ("W_q", "W_k", "W_v", "W_o"):
        assert getattr(diff, name).weight.shape == getattr(mha, name).weight.shape


def test_attend_refuses_a_bias_or_sink_it_would_ignore():
    m = _diff(_build("diff", CFG))
    q, k = torch.randn(1, 4, 3, 8), torch.randn(1, 4, 3, 8)
    mask = torch.ones(3, 3, dtype=torch.bool)
    with pytest.raises(ValueError, match="bias or sink"):
        m._attend(q, k, k, mask, torch.zeros(1, 4, 3, 3), None)
    with pytest.raises(ValueError, match="bias or sink"):
        m._attend(q, k, k, mask, None, torch.zeros(4))


def test_odd_n_heads_raises():
    with pytest.raises(ValueError, match="even"):
        _build("diff", dataclasses.replace(CFG, n_heads=3, n_kv_heads=1, head_dim=8, d_model=24))


def test_kv_heads_must_divide_diff_heads():
    # 6 query heads -> h = 3 differential heads; 2 key/value heads do not divide 3.
    cfg = dataclasses.replace(CFG, n_heads=6, n_kv_heads=2, d_model=48)
    with pytest.raises(ValueError, match="n_kv_heads"):
        _build("diff", cfg)


def test_unset_kv_heads_equal_to_n_heads_raises():
    """n_kv_heads counts differential heads, so it cannot exceed n_heads // 2."""
    with pytest.raises(ValueError, match="n_kv_heads"):
        _build("diff", dataclasses.replace(CFG, n_kv_heads=CFG.n_heads))


@pytest.mark.parametrize("positional", ["alibi", "t5", "shaw"])
def test_bias_schemes_are_rejected(positional: str):
    with pytest.raises(ValueError, match="cannot use positional scheme"):
        _build("diff", CFG, positional=positional)


@pytest.mark.parametrize("n_kv_heads", [2, 1])
def test_cache_bytes_formula_and_measurement(n_kv_heads: int):
    """cache_bytes = 2 * h_kv * 2d * T * B * elsize, and it is what is actually stored."""
    cfg = dataclasses.replace(CFG, n_kv_heads=n_kv_heads)
    m = _build("diff", cfg)
    T, B = 11, 2
    assert m.cache_bytes(T, torch.float32, B) == 2 * n_kv_heads * 2 * cfg.head_dim * T * B * 4
    cache = m.init_cache(B, torch.device("cpu"), torch.float32)
    assert isinstance(cache, KVCache)
    with torch.no_grad():
        m(torch.randn(B, T, cfg.d_model), torch.arange(T), cache)
    assert cache.nbytes() == m.cache_bytes(T, torch.float32, B)


def test_cache_bytes_equal_mha_only_when_kv_heads_are_half_the_heads():
    full = _build("mha", CFG).cache_bytes(64, torch.float32)
    assert (
        _build("diff", dataclasses.replace(CFG, n_kv_heads=2)).cache_bytes(64, torch.float32)
        == full
    )
    assert (
        _build("diff", dataclasses.replace(CFG, n_kv_heads=1)).cache_bytes(64, torch.float32)
        == full // 2
    )


def test_sdpa_matches_reference(make_mixer: MakeMixer):
    ref = _diff(make_mixer("diff"))
    fast = _diff(make_mixer("diff", impl="sdpa"))
    fast.load_state_dict(ref.state_dict())
    x = torch.randn(2, 13, 32)
    with torch.no_grad():
        a, _ = ref(x, torch.arange(13))
        b, _ = fast(x, torch.arange(13))
    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)


def test_aux_loss_is_none(make_mixer: MakeMixer):
    m = make_mixer("diff")
    m(torch.randn(1, 5, 32), torch.arange(5))
    assert m.aux_loss is None
