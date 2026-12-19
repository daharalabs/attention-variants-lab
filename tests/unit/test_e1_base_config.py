"""The E1 base config: its size, its hybrid-ready depth, and the softmax-implementation rule.

``configs/e1_base.yaml`` is the model every E1 arm trains. These tests pin its parameter count
(about 30M *non-embedding* parameters, spec Section 11), check that every registered mixer
builds at its dimensions, and check the two choices the results must state: no run sets a
softmax ``impl`` (so GPU speed columns compare the same softmax) and the token embedding's
weight decay is written down.

Every model here is built on the ``meta`` device: shapes and parameter counts are exact but no
memory is allocated and no weight is initialised, so building all registered mixers at E1 size
takes a few seconds on CPU.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

import attnlab.attention  # noqa: F401  (imports every mixer module, which registers it)
from _kwargs import positional_for
from attnlab.attention.registry import mixer_class
from attnlab.models.decoder import DecoderLM
from attnlab.train.config import RunConfig, load_config

pytestmark = pytest.mark.unit

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "e1_base.yaml"
TARGET = 30_000_000

# Overrides a mixer needs at E1 width and cannot do without: GQA must share key/value heads
# (n_kv_heads < n_heads), and differential attention counts its key/value heads per half.
E1_REQUIRED: dict[str, dict[str, Any]] = {"gqa": {"n_kv_heads": 2}, "diff": {"n_kv_heads": 4}}


def _config() -> RunConfig:
    return load_config(CONFIG)


def _e1_model(**overrides: Any) -> DecoderLM:
    """The E1 model with ``overrides`` applied to its ``ModelConfig``, built on the meta device."""
    model_cfg = dataclasses.replace(_config().model, **overrides)
    with torch.device("meta"):
        return DecoderLM(model_cfg)


def test_e1_non_embedding_params_within_5_percent() -> None:
    model = _e1_model()
    n, total = model.num_non_embedding_params(), model.num_params()
    assert abs(n - TARGET) <= 0.05 * TARGET, f"non-embedding {n:,}, total {total:,}"
    # Pinned: change these only together with the numbers in the yaml header.
    assert (n, total) == (30_417_408, 56_148_992), f"non-embedding {n:,}, total {total:,}"


def test_e1_tokens_per_update_and_total_tokens() -> None:
    cfg = _config()
    per_update = cfg.data.batch_size * cfg.train.grad_accum * cfg.data.seq_len
    assert per_update == 65_536
    assert cfg.train.max_steps * per_update == 100_007_936  # spec: about 100M tokens
    assert cfg.data.seq_len <= cfg.model.max_seq_len


def test_e1_layers_fit_an_8_symbol_pattern() -> None:
    model = _e1_model(
        pattern="DDDGDDDG",
        pattern_map={"D": "gated_deltanet", "G": "gqa"},
        pattern_positional={"D": "nope"},
        n_kv_heads=2,
    )
    mixers = [type(block.mixer).__name__ for block in model.block_list]
    assert len(mixers) == 8
    assert mixers.count("GatedDeltaNet") == 6
    assert mixers.count("GQA") == 2


def test_every_mixer_builds_at_e1_dims(mixer_name: str) -> None:
    overrides = E1_REQUIRED.get(mixer_name, {})
    model = _e1_model(
        mixer=mixer_name,
        positional=positional_for(mixer_class(mixer_name)),
        **overrides,
    )
    cfg = model.cfg
    assert (cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.resolved_head_dim()) == (512, 8, 8, 64)
    assert all(p.is_meta for p in model.parameters())  # nothing was allocated
    # Per-arm counts differ (MQA fewer, MLA and NSA more); spec 6.1 reports them, it does not
    # match them. Every arm still has the same layers and an embedding of the E1 vocabulary.
    assert model.num_embedding_params() == 50_257 * 512
    assert model.num_non_embedding_params() > 0


def test_e1_never_sets_a_softmax_impl() -> None:
    model_cfg = _config().model
    assert "impl" not in model_cfg.mixer_kwargs
    assert all("impl" not in kwargs for kwargs in model_cfg.pattern_kwargs.values())
    assert _e1_model().softmax_impls() == ["reference"]


@pytest.mark.parametrize(
    ("mixer", "expected"),
    [("mha", ["reference"]), ("mla", []), ("nsa", []), ("csa", []), ("gated_deltanet", [])],
)
def test_softmax_impls_lists_the_switch_each_mixer_has(mixer: str, expected: list[str]) -> None:
    """Mixers without an ``impl`` switch (MLA, NSA, CSA, recurrent) always run the reference."""
    model = _e1_model(mixer=mixer, positional=positional_for(mixer_class(mixer)))
    assert model.softmax_impls() == expected


def test_softmax_impls_is_sorted_and_distinct() -> None:
    model = _e1_model(
        pattern="DG",
        pattern_map={"D": "gated_deltanet", "G": "gqa"},
        pattern_positional={"D": "nope"},
        pattern_kwargs={"G": {"impl": "sdpa"}},
        n_kv_heads=2,
    )
    assert model.softmax_impls() == ["sdpa"]
    mixed = _e1_model(
        pattern="MG",
        pattern_map={"M": "mha", "G": "gqa"},
        pattern_kwargs={"G": {"impl": "sdpa"}},
        n_kv_heads=2,
    )
    assert mixed.softmax_impls() == ["reference", "sdpa"]


def test_e1_records_the_decay_choice() -> None:
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    assert "decay_token_embedding" in raw["optim"]  # written down, not left to the default
    assert raw["optim"]["decay_token_embedding"] is False
    assert _config().optim.decay_token_embedding is False


def test_e1_yaml_header_states_the_softmax_rule() -> None:
    header = "\n".join(
        line for line in CONFIG.read_text(encoding="utf-8").splitlines() if line.startswith("#")
    )
    assert "30,417,408" in header and "56,148,992" in header
    assert "impl=reference" in header
