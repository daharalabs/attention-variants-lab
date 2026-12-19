"""Regression: per-schedule cache bytes of the 30M base dimensions, pinned as integers.

The numbers come from the per-mixer formulas, worked by hand (bf16, so 2 bytes an element;
``base_30m`` dimensions with 8 layers: ``d_model`` 384, 6 heads of 64, 2 KV heads for the
``gqa`` layers, ``conv_size`` 4 for the ``gated_deltanet`` layers):

* ``gqa`` layer: ``2 (K and V) * 2 KV heads * 64 * T * 2 bytes = 512 T`` bytes.
* ``gated_deltanet`` layer, independent of T: a float32 state ``4 * 6 * 64 * 64 = 98,304``
  plus the short-conv tails ``2 * (4 - 1) * (2 * 384 + 384) = 6,912``, i.e. ``105,216``.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch

from attnlab.models.config import ModelConfig
from attnlab.models.schedule import schedule_cache_table

pytestmark = pytest.mark.regression

GQA_PER_TOKEN = 512
DELTANET_LAYER = 105_216

PINNED: dict[tuple[str, int], int] = {
    ("GGGGGGGG", 1024): 4_194_304,
    ("GGGGGGGG", 8192): 33_554_432,
    ("DDDDDDDD", 1024): 841_728,
    ("DDDDDDDD", 8192): 841_728,
    ("DDDGDDDG", 1024): 1_679_872,
    ("DDDGDDDG", 8192): 9_019_904,
    ("GGDDDDDD", 1024): 1_679_872,
    ("GGDDDDDD", 8192): 9_019_904,
    ("DDDDDDGG", 1024): 1_679_872,
    ("DDDDDDGG", 8192): 9_019_904,
    ("DDDDDDDG", 1024): 1_260_800,
    ("DDDDDDDG", 8192): 4_930_816,
    ("DGDGDGDG", 1024): 2_518_016,
    ("DGDGDGDG", 8192): 17_198_080,
}


def _base_30m() -> ModelConfig:
    return ModelConfig(
        vocab_size=64,  # the cache does not depend on the vocabulary; keeps the build cheap
        d_model=384,
        n_layers=8,
        n_heads=6,
        n_kv_heads=2,
        head_dim=64,
        ffn_hidden=1024,
        max_seq_len=1024,
        positional="rope",
        pattern_positional={"D": "nope"},
    )


def test_schedule_cache_bytes_pinned() -> None:
    patterns = sorted({p for p, _ in PINNED})
    rows = schedule_cache_table(_base_30m(), patterns, [1024, 8192], torch.bfloat16)
    assert {(r["pattern"], r["context_len"]): r["total_bytes"] for r in rows} == PINNED


@pytest.mark.parametrize(("pattern", "context_len"), sorted(PINNED))
def test_pinned_numbers_follow_the_formulas(pattern: str, context_len: int) -> None:
    """The literals above are not just a snapshot: each equals the hand formula."""
    g, d = pattern.count("G"), pattern.count("D")
    assert PINNED[pattern, context_len] == g * GQA_PER_TOKEN * context_len + d * DELTANET_LAYER


def test_script_prints_the_pinned_rows(capsys: pytest.CaptureFixture[str]) -> None:
    """``scripts/schedule_cache_table.py`` on ``base_30m.yaml`` reproduces the pinned bytes."""
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(
        "schedule_cache_table", root / "scripts" / "schedule_cache_table.py"
    )
    assert spec is not None and spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    assert script.main(["--config", str(root / "configs" / "base_30m.yaml")]) == 0
    out = capsys.readouterr().out
    assert "| DDDGDDDG | 1,024 | 1,679,872 |" in out
    assert "| GGGGGGGG | 8,192 | 33,554,432 |" in out
    assert "n_layers=8 (config has 6)" in out
