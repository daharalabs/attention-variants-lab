"""Integration: recalibrating a trained RoPE checkpoint after DroPE (issue #5 acceptance)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from attnlab.models.config import ModelConfig
from attnlab.models.decoder import DecoderLM
from attnlab.positional.base import NoPE
from attnlab.train.checkpoint import load_checkpoint
from attnlab.train.config import RunConfig, load_config
from attnlab.train.loop import train
from attnlab.train.results import validate_run_result

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]
SMOKE = ROOT / "configs" / "smoke.yaml"
FIXTURE = ROOT / "tests" / "fixtures" / "tiny_corpus"


def _smoke(tmp_path: Path, *overrides: str) -> RunConfig:
    return load_config(
        SMOKE,
        [
            f"data.data_dir={FIXTURE}",
            f"results_dir={tmp_path / 'results'}",
            f"checkpoint_dir={tmp_path / 'checkpoints'}",
            "train.max_steps=10",
            "train.eval_every=5",
            *overrides,
        ],
    )


def _read(path: Path) -> dict[str, Any]:
    obj: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return obj


@pytest.mark.parametrize("qk_norm", [False, True])
def test_recalibrate_from_checkpoint(tmp_path: Path, qk_norm: bool):
    # Pretrain with RoPE for 10 steps, then continue from its final checkpoint with RoPE dropped.
    # The checkpoint holds a RoPE model without QK norms, so with qk_norm=True this also proves
    # the transform runs after the weights are loaded (the strict load would fail otherwise).
    first = _read(train(_smoke(tmp_path, "run=pretrain")))
    flag = "true" if qk_norm else "false"
    spec = {"name": "drope", "qk_norm": qk_norm}
    cfg = _smoke(
        tmp_path,
        "run=recalibrate",
        f"init_from={first['checkpoint']}",
        f"transforms=[{{name: drope, qk_norm: {flag}}}]",
    )
    assert cfg.transforms == [spec]

    obj = _read(train(cfg))
    validate_run_result(obj)

    assert obj["config"]["transforms"] == [spec]
    assert obj["config"]["model"]["positional"] == "nope"
    assert (obj["config"]["model"]["mixer_kwargs"].get("qk_norm") is True) == qk_norm
    assert cfg.model.positional == "rope"  # the caller's config is not edited by the run

    history = obj["metrics"]["history"]
    assert math.isfinite(obj["metrics"]["final_train_loss"])
    assert math.isfinite(obj["metrics"]["final_val_loss"])
    assert history[-1]["train_loss"] < history[0]["train_loss"]

    # The saved checkpoint rebuilds the dropped model from its own config.
    model = DecoderLM(ModelConfig.from_dict(obj["config"]["model"]))
    load_checkpoint(Path(obj["checkpoint"]), model=model)
    assert all(isinstance(b.mixer.pos, NoPE) for b in model.block_list)
