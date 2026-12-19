"""Tests for hybrid layer patterns (``DDDGDDDG``) and the per-schedule cache-bytes table."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from attnlab.attention.deltanet import DeltaNet
from attnlab.attention.gated_deltanet import GatedDeltaNet
from attnlab.attention.mha import GQA
from attnlab.eval.decode import measured_cache_bytes
from attnlab.models.config import ModelConfig
from attnlab.models.decoder import DecoderLM
from attnlab.models.schedule import parse_pattern, schedule_cache_table

pytestmark = pytest.mark.unit

DEFAULT_MAP = {"D": "gated_deltanet", "G": "gqa"}


def _tiny(**overrides: object) -> ModelConfig:
    base: dict[str, object] = {
        "vocab_size": 64,
        "d_model": 32,
        "n_layers": 8,
        "n_heads": 4,
        "n_kv_heads": 2,
        "head_dim": 8,
        "max_seq_len": 64,
        "pattern": "DDDGDDDG",
        "positional": "rope",
        "pattern_positional": {"D": "nope"},
    }
    return ModelConfig(**{**base, **overrides})  # type: ignore[arg-type]


def test_parse_dddg() -> None:
    names = parse_pattern("DDDGDDDG", 16, DEFAULT_MAP)
    assert len(names) == 16
    assert names == (["gated_deltanet"] * 3 + ["gqa"]) * 4
    assert names.count("gated_deltanet") == 12
    assert names.count("gqa") == 4


def test_parse_uses_the_given_map() -> None:
    assert parse_pattern("DG", 4, {"D": "deltanet", "G": "mla"}) == ["deltanet", "mla"] * 2


def test_pattern_not_dividing_layers_raises() -> None:
    with pytest.raises(ValueError, match="divide"):
        parse_pattern("DDDGDDDG", 12, DEFAULT_MAP)
    with pytest.raises(ValueError, match="divide"):
        _tiny(n_layers=6).layer_specs()


def test_empty_pattern_raises() -> None:
    with pytest.raises(ValueError, match="empty"):
        parse_pattern("", 8, DEFAULT_MAP)


def test_unknown_symbol_raises() -> None:
    with pytest.raises(ValueError, match="'X'"):
        parse_pattern("DDXG", 4, DEFAULT_MAP)
    with pytest.raises(ValueError, match="'G'"):
        parse_pattern("DG", 2, {"D": "deltanet"})


def test_empty_map_means_the_default_map() -> None:
    assert parse_pattern("DG", 2, {}) == ["gated_deltanet", "gqa"]
    assert [s.mixer for s in _tiny().layer_specs()] == (["gated_deltanet"] * 3 + ["gqa"]) * 2


def test_default_map_builds_the_hybrid() -> None:
    model = DecoderLM(_tiny())
    kinds = [type(b.mixer) for b in model.block_list]
    assert kinds == ([GatedDeltaNet] * 3 + [GQA]) * 2
    # D layers use the explicit override, G layers the model-wide scheme
    assert [b.mixer.pos.name for b in model.block_list] == (["nope"] * 3 + ["rope"]) * 2


def test_default_map_gqa_needs_explicit_n_kv_heads() -> None:
    # "gqa" refuses n_kv_heads == n_heads (that is MHA under another label), so the default
    # map builds only when n_kv_heads is set below n_heads; an unset value fails loudly.
    with pytest.raises(ValueError, match="n_kv_heads"):
        DecoderLM(_tiny(n_kv_heads=None))
    assert len(DecoderLM(_tiny(n_kv_heads=2)).block_list) == 8


def test_incompatible_positional_needs_override() -> None:
    with pytest.raises(ValueError, match="cannot use positional scheme 'rope'"):
        DecoderLM(_tiny(pattern_positional={}))
    assert len(DecoderLM(_tiny(pattern_positional={"D": "nope"})).block_list) == 8


def test_pattern_kwargs_go_to_their_symbol_only() -> None:
    cfg = _tiny(pattern_kwargs={"D": {"chunk_size": 4, "conv_size": 2}})
    specs = cfg.layer_specs()
    assert specs[0].mixer_kwargs == {"chunk_size": 4, "conv_size": 2}
    assert specs[3].mixer_kwargs == {}
    first = DecoderLM(cfg).block_list[0].mixer
    assert isinstance(first, DeltaNet)
    assert (first.chunk_size, first.conv_size) == (4, 2)


def test_custom_map_swaps_the_mixers() -> None:
    cfg = _tiny(pattern="DG", pattern_map={"D": "deltanet", "G": "mha"}, n_kv_heads=None)
    assert [s.mixer for s in cfg.layer_specs()] == ["deltanet", "mha"] * 4


def test_symbols_outside_the_map_in_overrides_raise() -> None:
    with pytest.raises(ValueError, match="'Z'"):
        _tiny(pattern_positional={"Z": "nope"}).layer_specs()
    with pytest.raises(ValueError, match="'Z'"):
        _tiny(pattern_kwargs={"Z": {}}).layer_specs()


def test_resolution_order_layers_then_pattern_then_mixer() -> None:
    explicit = _tiny(layers=["mha"] * 8, positional="rope")
    assert {s.mixer for s in explicit.layer_specs()} == {"mha"}  # layers beats pattern
    assert {s.positional for s in explicit.layer_specs()} == {"rope"}
    no_pattern = _tiny(pattern=None, mixer="mqa")
    assert {s.mixer for s in no_pattern.layer_specs()} == {"mqa"}  # mixer is the last resort
    assert {s.mixer for s in _tiny().layer_specs()} == {"gated_deltanet", "gqa"}  # pattern wins


def test_pattern_fields_round_trip_through_to_dict() -> None:
    cfg = _tiny(pattern_map=DEFAULT_MAP, pattern_kwargs={"D": {"chunk_size": 4}})
    assert ModelConfig.from_dict(cfg.to_dict()) == cfg


def test_measured_equals_table_for_dddg() -> None:
    cfg = _tiny()
    model = DecoderLM(cfg)
    (row,) = schedule_cache_table(cfg, ["DDDGDDDG"], [33], torch.float32)
    assert row["total_bytes"] == measured_cache_bytes(model, 33, dtype=torch.float32)
    assert row["total_bytes"] == model.cache_bytes(33, torch.float32)


def test_table_rows() -> None:
    cfg = _tiny()
    rows = schedule_cache_table(cfg, ["GGGGGGGG", "DDDGDDDG"], [16, 32], torch.float32)
    assert [(r["pattern"], r["context_len"]) for r in rows] == [
        ("GGGGGGGG", 16),
        ("GGGGGGGG", 32),
        ("DDDGDDDG", 16),
        ("DDDGDDDG", 32),
    ]
    assert [(r["kv_layers"], r["state_layers"]) for r in rows] == [(8, 0)] * 2 + [(2, 6)] * 2
    assert all(r["bytes_per_token"] == r["total_bytes"] / r["context_len"] for r in rows)
    # attention-only bytes double with the context; the hybrid's state part does not
    assert rows[1]["total_bytes"] == 2 * rows[0]["total_bytes"]
    assert rows[3]["total_bytes"] < 2 * rows[2]["total_bytes"]


def test_table_overrides_n_layers_without_touching_the_config() -> None:
    cfg = _tiny(n_layers=6, pattern=None, layers=None)  # 6 layers cannot hold an 8-symbol pattern
    (row,) = schedule_cache_table(cfg, ["DDDGDDDG"], [8], torch.float32)
    assert row["kv_layers"] + row["state_layers"] == 8
    assert cfg.n_layers == 6
    assert dataclasses.replace(cfg, n_layers=8).n_layers == 8


def test_dddgdddg_prefill_then_decode_matches_full_forward() -> None:
    # Mixed cache kinds (state + KV) must stay consistent across a prefill and single-token steps.
    torch.manual_seed(0)
    model = DecoderLM(_tiny()).double()
    idx = torch.randint(0, 64, (2, 13))
    full = model(idx).logits
    caches = model.init_caches(2, idx.device, torch.float64)
    prefill = model(idx[:, :7], caches=caches).logits
    steps = [model(idx[:, t : t + 1], caches=caches).logits for t in range(7, 13)]
    torch.testing.assert_close(torch.cat([prefill, *steps], dim=1), full, atol=1e-10, rtol=0)
