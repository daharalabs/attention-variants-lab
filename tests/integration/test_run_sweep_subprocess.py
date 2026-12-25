"""``scripts/run_sweep.py`` against the real training command line, on the fixture corpus.

A two-run sweep of a tiny model: the results appear, the finished run's checkpoint is slimmed
and still loads, a second pass skips the run, and a run that diverges is recorded as diverged
(the runner reads that from the subprocess's traceback).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch
import yaml

from attnlab.models.decoder import DecoderLM
from attnlab.train.checkpoint import load_checkpoint
from attnlab.train.config import load_config

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]


def _script(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    spec = importlib.util.spec_from_file_location("run_sweep", ROOT / "scripts" / "run_sweep.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "run_sweep", module)
    spec.loader.exec_module(module)
    return module


def test_sweep_trains_skips_and_records_divergence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_sweep = _script(monkeypatch)
    raw = yaml.safe_load((ROOT / "configs" / "smoke.yaml").read_text(encoding="utf-8"))
    raw["model"].update(d_model=32, n_layers=1, head_dim=8, ffn_hidden=64)
    raw["data"].update(data_dir=str(ROOT / "tests" / "fixtures" / "tiny_corpus"), batch_size=2)
    raw["train"].update(max_steps=4, eval_every=2, eval_batches=1)
    config = tmp_path / "tiny.yaml"
    config.write_text(yaml.safe_dump(raw), encoding="utf-8")

    sweep = run_sweep.Sweep(config, tmp_path, smoke=True)
    arm = run_sweep.load_plan().arm("mha")
    good, bad = run_sweep.Run(arm, 1e-3, 0), run_sweep.Run(arm, 1e30, 0)
    # allow_dirty: the test must pass in a checkout with work in progress
    first = run_sweep.execute(sweep, [bad, good], allow_dirty=True)
    assert first.done == [good.name], first.text() + sweep.log_file(good).read_text()
    assert [name for name, _ in first.failed] == [bad.name]
    record = json.loads(sweep.failure_file(bad).read_text(encoding="utf-8"))
    assert record["status"] == "diverged", record

    final = sweep.checkpoint_dir(good) / "final.pt"
    assert set(torch.load(final, weights_only=True)) == {"model", "step", "config"}
    model = DecoderLM(load_config(config, sweep.overrides(good)).model)
    assert load_checkpoint(final, model=model)[0] == 4

    launched_at = json.loads((sweep.checkpoint_dir(good) / "launch.json").read_text())
    assert (
        launched_at["git_commit"] == json.loads(sweep.result_file(good).read_text())["git_commit"]
    )

    second = run_sweep.execute(sweep, [bad, good], allow_dirty=True)
    assert second.skipped == [good.name] and not second.done
    assert [name for name, _ in second.failed] == [bad.name]
    assert second.failed[0][1].startswith("diverged on an earlier launch")
