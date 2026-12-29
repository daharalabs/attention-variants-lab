"""The E1 proxy configs: their sizes and budgets, and that every arm builds at both scales.

``configs/e1_proxy_s.yaml`` and ``e1_proxy_m.yaml`` are the E1 base scaled down to train on a
Mac; ``configs/e1_arms.yaml`` lists the 28 arms. These tests pin the two scales' parameter
counts and token budgets, check that nothing else drifted from ``e1_base.yaml``, and build
every arm at both scales with a tiny forward pass on the CPU.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import sys
from collections import Counter
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch

import attnlab.attention  # noqa: F401  (imports every mixer module, which registers it)
from attnlab.models.decoder import DecoderLM
from attnlab.train.config import load_config

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"


def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("run_sweep", ROOT / "scripts" / "run_sweep.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["run_sweep"] = module  # dataclasses look their module up while it is loading
    spec.loader.exec_module(module)
    return module


run_sweep = _script()
PLAN = run_sweep.load_plan()
ARM_NAMES = [arm.name for arm in PLAN.arms]

# (d_model, n_layers, n_heads, head_dim, ffn_hidden), tokens per update, total tokens,
# (non-embedding parameters, total parameters) of the MHA arm
SCALES = {
    "s": ((256, 4, 4, 64, 896), 16_384, 25_001_984, (3_803_392, 16_669_184)),
    "m": ((384, 6, 6, 64, 1344), 32_768, 50_003_968, (12_833_664, 32_132_352)),
}
# ffn_matched_mqa and the non-embedding parameters of (MQA, MHA with that FFN)
MATCHED = {"s": (768, 3_410_176, 3_410_176), "m": (1152, 11_359_104, 11_506_560)}


def _sweep(scale: str) -> Any:
    return run_sweep.Sweep(run_sweep.SCALE_CONFIGS[scale])


@pytest.mark.parametrize("scale", ["s", "m"])
def test_scale_shapes_budget_and_parameter_counts(scale: str) -> None:
    shapes, per_update, total_tokens, params = SCALES[scale]
    cfg = load_config(CONFIGS / f"e1_proxy_{scale}.yaml")
    m = cfg.model
    assert (m.d_model, m.n_layers, m.n_heads, m.head_dim, m.ffn_hidden) == shapes
    assert cfg.experiment == f"e1_proxy_{scale}"
    assert cfg.data.batch_size * cfg.train.grad_accum * cfg.data.seq_len == per_update
    assert cfg.train.max_steps * per_update == total_tokens
    assert cfg.data.seq_len <= m.max_seq_len
    with torch.device("meta"):
        model = DecoderLM(m)
    assert (model.num_non_embedding_params(), model.num_params()) == params
    header = (CONFIGS / f"e1_proxy_{scale}.yaml").read_text(encoding="utf-8")
    assert f"{params[0]:,}" in header and f"{total_tokens:,}" in header


@pytest.mark.parametrize("scale", ["s", "m"])
def test_proxy_configs_differ_from_e1_base_only_where_meant(scale: str) -> None:
    base = load_config(CONFIGS / "e1_base.yaml").to_dict()
    proxy = load_config(CONFIGS / f"e1_proxy_{scale}.yaml").to_dict()
    differing = {
        f"{section}.{key}"
        for section in ("model", "data", "optim", "train")
        for key in proxy[section]
        if proxy[section][key] != base[section][key]
    }
    expected = {
        "model.d_model",
        "model.n_layers",
        "model.n_heads",
        "model.ffn_hidden",
        "data.batch_size",
        "train.keep_last_checkpoints",
    }
    if scale == "m":
        expected |= {"train.grad_accum"}
    assert differing - expected == set()
    assert proxy["train"]["checkpoint_every"] == 250
    assert proxy["train"]["keep_last_checkpoints"] == 1
    assert (proxy["optim"]["warmup_steps"], proxy["train"]["eval_every"]) == (150, 100)


def test_the_plan_lists_28_arms_by_family() -> None:
    assert len(PLAN.arms) == 28
    assert Counter(a.family for a in PLAN.arms) == {
        "softmax": 12,  # six mixers and controls plus six positional schemes
        "window": 5,
        "latent": 1,
        "sparse": 5,
        "recurrent": 5,
    }
    assert PLAN.lr_grid == (1e-3, 2e-3, 4e-3, 8e-3, 1.6e-2)
    assert PLAN.seeds == {"s": (0, 1), "m": (0,)}
    assert {a.name: a.seeds for a in PLAN.arms if a.seeds is not None} == {"kda": (0,)}
    assert PLAN.run_last == ("mha_shaw", "kda")
    assert PLAN.lr_representative == {
        "softmax": "mha",
        "window": "sliding_window",
        "latent": "mla",
        "sparse": "dsa",
        "recurrent": "gated_deltanet",
    }
    assert PLAN.proxy_m_arms == (
        "mha",
        "gqa",
        "mla",
        "sliding_window",
        "dsa",
        "nsa",
        "gated_deltanet",
        "linear",
    )


def test_the_top_10_arms_of_the_4m_leaderboard_have_a_third_seed_at_proxy_s_only() -> None:
    third = {
        "gated_deltanet",
        "sliding_window",
        "gqa",
        "mha_param_matched",
        "streaming_sink",
        "gated_attention",
        "mha_shaw",
        "mqa",
        "topk",
        "mha",
    }
    for arm in PLAN.arms:
        expected = (0, 1, 2) if arm.name in third else (0,) if arm.name == "kda" else (0, 1)
        assert PLAN.arm_seeds(arm, "s") == expected, arm.name
        assert PLAN.arm_seeds(arm, "m") == (0,), arm.name


def test_arm_names_say_what_the_arm_changes() -> None:
    sweep = _sweep("s")
    for arm in PLAN.arms:
        model = sweep.expected_config(run_sweep.Run(arm, 1e-3, 0))["model"]
        if arm.name.startswith("mha_") and arm.name != "mha_param_matched":
            assert (model["mixer"], f"mha_{model['positional']}") == ("mha", arm.name)
        elif arm.name != "mha_param_matched":
            assert model["mixer"] == arm.name
            assert model["positional"] == ("nope" if arm.family == "recurrent" else "rope")


@pytest.mark.parametrize("scale", ["s", "m"])
def test_param_matched_mha_is_the_closest_to_mqa(scale: str) -> None:
    hidden, mqa_params, matched_params = MATCHED[scale]
    base = load_config(CONFIGS / f"e1_proxy_{scale}.yaml").model
    assert run_sweep.ffn_matched_mqa(base) == hidden

    def count(**changes: Any) -> int:
        with torch.device("meta"):
            return DecoderLM(dataclasses.replace(base, **changes)).num_non_embedding_params()

    assert count(mixer="mqa", n_kv_heads=1) == mqa_params
    assert count(ffn_hidden=hidden) == matched_params
    for other in (hidden - 64, hidden + 64):
        assert abs(count(ffn_hidden=other) - mqa_params) >= abs(matched_params - mqa_params)


@pytest.mark.parametrize("scale", ["s", "m"])
@pytest.mark.parametrize("arm_name", ARM_NAMES)
def test_every_arm_builds_and_runs_forward(scale: str, arm_name: str) -> None:
    sweep = _sweep(scale)
    run = run_sweep.Run(PLAN.arm(arm_name), 1e-3, 0)
    cfg = load_config(ROOT / sweep.config, sweep.overrides(run))
    torch.manual_seed(0)
    model = DecoderLM(cfg.model)
    with torch.no_grad():
        out = model(torch.arange(12).reshape(1, 12))
    assert out.logits.shape == (1, 12, cfg.model.vocab_size)
    assert torch.isfinite(out.logits).all()
    assert model.softmax_impls() in ([], ["reference"])  # no arm sets a softmax impl
