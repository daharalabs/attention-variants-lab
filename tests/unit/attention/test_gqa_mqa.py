"""Acceptance tests for grouped-query and multi-query attention (issue #6).

They check the three family members against each other and against a hand-written formula, so
a regression in how key/value heads are shared shows up as a failed equivalence rather than as
a quietly different model. Basic shape, cache-formula and divisibility checks live in
``test_mha.py``.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable

import pytest
import torch

from attnlab.attention.base import Mixer, MixerConfig
from attnlab.attention.mha import MHA
from attnlab.attention.registry import build_mixer
from attnlab.positional.base import PositionalScheme
from attnlab.positional.registry import build_positional

pytestmark = pytest.mark.unit

MakeMixer = Callable[..., Mixer]


def _mha(mixer: Mixer) -> MHA:
    assert isinstance(mixer, MHA)
    return mixer


def _positional(kind: str, cfg: MixerConfig) -> PositionalScheme:
    return build_positional(
        kind,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        head_dim=cfg.head_dim,
        max_seq_len=cfg.max_seq_len,
    )


def _mixer_with(name: str, cfg: MixerConfig, source: Mixer) -> MHA:
    """Build ``name`` (RoPE) with ``cfg`` and copy ``source``'s weights into it."""
    mixer = _mha(build_mixer(name, cfg, _positional("rope", cfg), 0))
    mixer.load_state_dict(source.state_dict())
    return mixer


def test_gqa_equals_mha_with_repeated_kv_weights(tiny_mixer_cfg: MixerConfig):
    # GQA is MHA whose per-head key/value projections are tied in groups: give every query
    # head in a group a copy of its group's K and V weights and the outputs must be identical.
    torch.manual_seed(0)
    cfg = tiny_mixer_cfg  # H = 4, n_kv_heads = 2
    d, group = cfg.head_dim, cfg.n_heads // cfg.n_kv_heads
    gqa = _mha(build_mixer("gqa", cfg, _positional("rope", cfg), 0))
    mha = _mha(build_mixer("mha", cfg, _positional("rope", cfg), 0))
    assert gqa.n_kv_heads == 2 and mha.n_kv_heads == 4

    with torch.no_grad():
        mha.W_q.weight.copy_(gqa.W_q.weight)
        mha.W_o.weight.copy_(gqa.W_o.weight)
        for tied, full in ((gqa.W_k, mha.W_k), (gqa.W_v, mha.W_v)):
            per_head = tied.weight.view(cfg.n_kv_heads, d, cfg.d_model)
            full.weight.copy_(per_head.repeat_interleave(group, dim=0).reshape(-1, cfg.d_model))

    x = torch.randn(2, 11, cfg.d_model)
    positions = torch.arange(11)
    torch.testing.assert_close(gqa(x, positions)[0], mha(x, positions)[0], atol=1e-6, rtol=1e-5)


def test_mqa_equals_gqa_with_one_group(tiny_mixer_cfg: MixerConfig):
    torch.manual_seed(0)
    # ``mqa`` ignores the fixture's ``n_kv_heads=2``: it always builds one key/value head.
    one_group = dataclasses.replace(tiny_mixer_cfg, n_kv_heads=1)
    mqa = _mha(build_mixer("mqa", tiny_mixer_cfg, _positional("rope", tiny_mixer_cfg), 0))
    gqa = _mixer_with("gqa", one_group, mqa)
    assert gqa.n_kv_heads == mqa.n_kv_heads == 1

    x = torch.randn(2, 11, tiny_mixer_cfg.d_model)
    positions = torch.arange(11)
    torch.testing.assert_close(gqa(x, positions)[0], mqa(x, positions)[0], atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("n_kv_heads", [1, 2])
def test_gqa_matches_naive_grouped_formula(tiny_mixer_cfg: MixerConfig, n_kv_heads: int):
    # head_h = softmax(Q_h K_{g(h)}^T / sqrt(d)) V_{g(h)} with g(h) = floor(h * G / H) for G
    # key/value heads, written without the module's head-sharing code and without positions
    # (NoPE) so that only the head-sharing rule is under test.
    torch.manual_seed(0)
    cfg = dataclasses.replace(tiny_mixer_cfg, n_kv_heads=n_kv_heads)
    gqa = _mha(build_mixer("gqa", cfg, _positional("nope", cfg), 0)).double()
    H, G, d, T = cfg.n_heads, n_kv_heads, cfg.head_dim, 9
    x = torch.randn(1, T, cfg.d_model, dtype=torch.float64)

    Q = (x[0] @ gqa.W_q.weight.T).view(T, H, d)  # [T, H, d]
    K = (x[0] @ gqa.W_k.weight.T).view(T, G, d)  # [T, G, d]
    V = (x[0] @ gqa.W_v.weight.T).view(T, G, d)
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool))
    heads = []
    for h in range(H):
        g = h * G // H
        scores = Q[:, h] @ K[:, g].T / math.sqrt(d)
        weights = torch.softmax(scores.masked_fill(~causal, float("-inf")), dim=-1)
        heads.append(weights @ V[:, g])
    expected = torch.cat(heads, dim=-1) @ gqa.W_o.weight.T

    y, _ = gqa(x, torch.arange(T))
    torch.testing.assert_close(y[0], expected, atol=1e-10, rtol=0)


def test_cache_bytes_scale_with_kv_heads(make_mixer: MakeMixer):
    # Tiny config: H = 4, n_kv_heads = 2, so mha : gqa : mqa hold 4 : 2 : 1 key/value heads.
    # Checked on the analytic formula and on the bytes a real prefill leaves in the cache.
    torch.manual_seed(0)
    T, dtype = 12, torch.float32
    analytic, measured = {}, {}
    for name in ("mha", "gqa", "mqa"):
        mixer = make_mixer(name)
        analytic[name] = mixer.cache_bytes(T, dtype)
        cache = mixer.init_cache(1, torch.device("cpu"), dtype)
        _, cache = mixer(torch.randn(1, T, mixer.cfg.d_model), torch.arange(T), cache)
        assert cache is not None
        measured[name] = cache.nbytes()
    for sizes in (analytic, measured):
        assert sizes["mha"] == 4 * sizes["mqa"]
        assert sizes["gqa"] == 2 * sizes["mqa"]
    assert measured == analytic
