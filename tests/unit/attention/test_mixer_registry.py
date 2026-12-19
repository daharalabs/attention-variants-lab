"""Tests for the mixer base class and registry."""

from __future__ import annotations

import pytest
import torch

from attnlab.attention import registry
from attnlab.attention.base import Mixer, MixerConfig
from attnlab.attention.cache import Cache
from attnlab.attention.registry import (
    build_mixer,
    mixer_class,
    mixer_names,
    register_mixer,
)
from attnlab.positional.base import NoPE, PositionalScheme

pytestmark = pytest.mark.unit

CFG = MixerConfig(d_model=32, n_heads=4, n_kv_heads=4, head_dim=8, n_layers=2, max_seq_len=64)


class _Dummy(Mixer):
    accepts = frozenset({"none"})

    def forward(self, x, positions, cache=None):
        self.aux_loss = None
        return x, None

    def init_cache(self, batch, device, dtype) -> Cache:
        raise NotImplementedError

    def cache_bytes(self, context_len, dtype, batch=1) -> int:
        return 0


def _nope() -> NoPE:
    return NoPE(d_model=32, n_heads=4, head_dim=8, max_seq_len=64)


def _stub(kind_: str) -> PositionalScheme:
    class Stub(PositionalScheme):
        name = f"stub-{kind_}"
        kind = kind_  # type: ignore[assignment]

    return Stub(d_model=32, n_heads=4, head_dim=8, max_seq_len=64)


def test_build_mixer_unknown_name_lists_known(monkeypatch):
    monkeypatch.setattr(registry, "_MIXERS", {"alpha": _Dummy, "beta": _Dummy})
    with pytest.raises(KeyError, match="alpha") as exc:
        build_mixer("gamma", CFG, _nope(), 0)
    assert "beta" in str(exc.value)
    with pytest.raises(KeyError, match="alpha"):
        mixer_class("gamma")


def test_build_mixer_passes_kwargs_and_stores_pos(monkeypatch):
    monkeypatch.setattr(registry, "_MIXERS", {})

    @register_mixer("kw")
    class Kw(_Dummy):
        def __init__(self, cfg, pos, layer_idx, *, extra=1):
            super().__init__(cfg, pos, layer_idx)
            self.extra = extra

    pos = _nope()
    m = build_mixer("kw", CFG, pos, 1, extra=5)
    assert isinstance(m, Kw) and m.extra == 5
    assert m.pos is pos and m.layer_idx == 1 and m.cfg is CFG
    assert m.aux_loss is None
    assert mixer_names() == ["kw"]
    assert mixer_class("kw") is Kw


def test_mixer_names_sorted(monkeypatch):
    monkeypatch.setattr(registry, "_MIXERS", {})
    for n in ("zeta", "alpha", "mid"):
        register_mixer(n)(type(n, (_Dummy,), {}))
    assert mixer_names() == ["alpha", "mid", "zeta"]


def test_duplicate_mixer_registration_raises(monkeypatch):
    monkeypatch.setattr(registry, "_MIXERS", {})
    register_mixer("dup")(_Dummy)
    with pytest.raises(ValueError, match="dup"):
        register_mixer("dup")(_Dummy)


def test_mixer_rejects_unsupported_positional_kind():
    for kind_ in ("rotary", "bias"):
        with pytest.raises(ValueError, match=rf"_Dummy.*stub-{kind_}"):
            _Dummy(CFG, _stub(kind_), 0)
    # kinds "none" and "additive" are always accepted
    _Dummy(CFG, _stub("none"), 0)
    _Dummy(CFG, _stub("additive"), 0)


def test_mixer_defaults():
    assert Mixer.accepts == frozenset({"none", "rotary"})
    assert Mixer.cache_kind == "kv"


def test_mixer_pos_is_rebindable():
    m = _Dummy(CFG, _nope(), 0)
    new = _stub("additive")
    m.pos = new
    assert m.pos is new
    x = torch.zeros(1, 2, 32)
    y, c = m(x, torch.arange(2))
    assert c is None and y is x
