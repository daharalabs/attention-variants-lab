"""Integration: the training loop end to end on the fixture corpus, on CPU."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch

from attnlab.models.config import ModelConfig
from attnlab.models.decoder import DecoderLM
from attnlab.train.__main__ import main
from attnlab.train.checkpoint import load_checkpoint
from attnlab.train.config import RunConfig, load_config
from attnlab.train.loop import forward_loss, train
from attnlab.train.results import validate_run_result

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]
SMOKE = ROOT / "configs" / "smoke.yaml"
FIXTURE = ROOT / "tests" / "fixtures" / "tiny_corpus"


def _smoke(tmp_path: Path, *overrides: str) -> RunConfig:
    """The shipped smoke config, redirected so that every output lands under ``tmp_path``."""
    return load_config(
        SMOKE,
        [
            f"data.data_dir={FIXTURE}",
            f"results_dir={tmp_path / 'results'}",
            f"checkpoint_dir={tmp_path / 'checkpoints'}",
            *overrides,
        ],
    )


def _read(path: Path) -> dict[str, Any]:
    obj: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return obj


def test_two_layer_model_loss_drops(tmp_path: Path) -> None:
    obj = _read(train(_smoke(tmp_path)))
    validate_run_result(obj)
    metrics = obj["metrics"]
    history = metrics["history"]
    assert [h["step"] for h in history] == [0, 20, 40]
    assert history[0]["val_loss"] is None
    assert history[0]["train_loss"] == pytest.approx(math.log(50257), abs=0.5)  # near-uniform init
    assert metrics["final_train_loss"] < 0.8 * history[0]["train_loss"]
    assert math.isfinite(metrics["final_val_loss"])
    assert metrics["final_val_loss"] == history[-1]["val_loss"]
    assert metrics["tokens_seen"] == 40 * 8 * 64
    assert metrics["train_tokens_per_s"] > 0
    assert metrics["peak_memory_bytes"] is None  # cpu
    assert obj["device"] == "cpu"
    assert obj["seed"] == 0
    assert Path(obj["checkpoint"]).is_file()
    assert Path(obj["checkpoint"]) == tmp_path / "checkpoints" / "smoke" / "smoke" / "final.pt"


def test_learning_rate_follows_the_schedule(tmp_path: Path) -> None:
    history = _read(train(_smoke(tmp_path)))["metrics"]["history"]
    assert history[0]["lr"] == pytest.approx(3e-3 / 5)  # first warmup step
    assert history[-1]["lr"] < 3e-3  # decayed by the last update


def test_periodic_checkpoints_and_grad_accum(tmp_path: Path) -> None:
    cfg = _smoke(tmp_path, "train.max_steps=4", "train.checkpoint_every=2", "train.grad_accum=2")
    obj = _read(train(cfg))
    ckpt_dir = tmp_path / "checkpoints" / "smoke" / "smoke"
    assert sorted(p.name for p in ckpt_dir.iterdir()) == ["final.pt", "step_2.pt"]
    assert obj["metrics"]["tokens_seen"] == 4 * 2 * 8 * 64
    model = DecoderLM(cfg.model)
    step, saved = load_checkpoint(ckpt_dir / "step_2.pt", model=model)
    assert step == 2
    assert saved == cfg.to_dict()
    assert load_checkpoint(ckpt_dir / "final.pt", model=model)[0] == 4


def test_same_seed_gives_identical_runs(tmp_path: Path) -> None:
    first = _read(train(_smoke(tmp_path / "a", "train.max_steps=3", "train.eval_every=3")))
    second = _read(train(_smoke(tmp_path / "b", "train.max_steps=3", "train.eval_every=3")))
    assert first["metrics"]["history"] == second["metrics"]["history"]


def test_init_from_starts_from_the_saved_weights(tmp_path: Path) -> None:
    first = _read(train(_smoke(tmp_path / "a", "train.max_steps=8", "train.eval_every=8")))
    cfg = _smoke(
        tmp_path / "b",
        "train.max_steps=1",
        "train.eval_every=1",
        f"init_from={first['checkpoint']}",
    )
    second = _read(train(cfg))
    # same seed, so the same first batch: only the starting weights differ
    assert (
        second["metrics"]["history"][0]["train_loss"] < first["metrics"]["history"][0]["train_loss"]
    )


def test_forward_loss_adds_the_mixer_auxiliary_loss(tmp_path: Path) -> None:
    model = DecoderLM(
        ModelConfig(vocab_size=64, d_model=32, n_layers=2, n_heads=4, head_dim=8, max_seq_len=16)
    )
    x = torch.randint(0, 64, (2, 8))
    y = torch.randint(0, 64, (2, 8))
    total, ce = forward_loss(model, x, y, autocast_dtype=None)
    assert torch.equal(total, ce)  # no mixer reports an auxiliary loss

    aux = torch.tensor(0.5)
    handle = model.block_list[0].mixer.register_forward_hook(
        lambda mixer, args, output: setattr(mixer, "aux_loss", aux)
    )
    total_with_aux, ce_with_aux = forward_loss(model, x, y, autocast_dtype=None)
    handle.remove()
    assert torch.equal(ce_with_aux, ce)
    assert total_with_aux.item() == pytest.approx(ce.item() + 0.5)


def test_data_longer_than_the_model_context_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="max_seq_len"):
        train(_smoke(tmp_path, "model.max_seq_len=32"))


def test_vocab_mismatch_with_the_shards_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="vocab_size"):
        train(_smoke(tmp_path, "model.vocab_size=1000"))


def test_cli_runs_a_config_with_overrides(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        [
            "--config",
            str(SMOKE),
            "--set",
            f"data.data_dir={FIXTURE}",
            f"results_dir={tmp_path / 'results'}",
            f"checkpoint_dir={tmp_path / 'checkpoints'}",
            "train.max_steps=2",
            "train.eval_every=2",
        ]
    )
    assert code == 0
    printed = capsys.readouterr().out.strip()
    assert Path(printed) == tmp_path / "results" / "smoke" / "smoke.json"
    validate_run_result(_read(Path(printed)))
