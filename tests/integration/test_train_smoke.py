"""Integration: the training loop end to end on the fixture corpus, on CPU."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from attnlab.data.shards import meta_sha256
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
    assert obj["schema_version"] == 2
    assert obj["numpy_version"] == np.__version__
    assert obj["data_meta_sha256"] == meta_sha256(FIXTURE)
    assert (
        metrics["num_embedding_params"] + metrics["num_non_embedding_params"]
        == (metrics["num_params"])
    )
    assert metrics["num_embedding_params"] > 0


def test_smoke_records_softmax_impls(tmp_path: Path) -> None:
    metrics = _read(train(_smoke(tmp_path, "train.max_steps=1", "train.eval_every=1")))["metrics"]
    assert metrics["softmax_impls"] == ["reference"]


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

    def numbers(obj: dict[str, Any]) -> list[dict[str, Any]]:
        # train_seconds is wall-clock time: it differs between any two runs
        return [
            {k: v for k, v in entry.items() if k != "train_seconds"}
            for entry in obj["metrics"]["history"]
        ]

    assert numbers(first) == numbers(second)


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


def _copied_corpus(tmp_path: Path) -> Path:
    corpus = tmp_path / "corpus"
    shutil.copytree(FIXTURE, corpus)
    return corpus


def test_corrupt_shard_fails_before_training(tmp_path: Path) -> None:
    corpus = _copied_corpus(tmp_path)
    shard = corpus / "train_000.bin"
    data = bytearray(shard.read_bytes())
    data[100] ^= 0xFF  # same length, different content
    shard.write_bytes(bytes(data))
    cfg = _smoke(tmp_path, f"data.data_dir={corpus}")
    with pytest.raises(ValueError, match=r"train_000\.bin.*sha256"):
        train(cfg)
    assert not (tmp_path / "checkpoints").exists()
    assert not (tmp_path / "results").exists()


def test_truncated_shard_fails_before_training(tmp_path: Path) -> None:
    corpus = _copied_corpus(tmp_path)
    shard = corpus / "val.bin"
    shard.write_bytes(shard.read_bytes()[:-20])
    with pytest.raises(ValueError, match=r"val\.bin"):
        train(_smoke(tmp_path, f"data.data_dir={corpus}"))


def test_wrong_shard_dtype_in_meta_fails_before_training(tmp_path: Path) -> None:
    corpus = _copied_corpus(tmp_path)
    meta = json.loads((corpus / "meta.json").read_text(encoding="utf-8"))
    meta["dtype"] = "uint32"
    (corpus / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match=r"uint32.*uint16"):
        train(_smoke(tmp_path, f"data.data_dir={corpus}"))


def test_existing_result_file_fails_fast_before_any_training(tmp_path: Path) -> None:
    existing = tmp_path / "results" / "smoke" / "smoke.json"
    existing.parent.mkdir(parents=True)
    existing.write_text("precious", encoding="utf-8")
    with pytest.raises(FileExistsError, match=r"smoke\.json.*different run name"):
        train(_smoke(tmp_path))
    assert existing.read_text(encoding="utf-8") == "precious"
    assert not (tmp_path / "checkpoints").exists()  # failed before any compute


def test_git_info_is_captured_once_at_the_start_of_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    def fake_git_info() -> dict[str, Any]:
        calls.append(1)
        return {"commit": "c0ffee", "dirty": True}

    monkeypatch.setattr("attnlab.train.loop.git_info", fake_git_info)
    # a second, different answer at the end of the run must never be asked for
    monkeypatch.setattr(
        "attnlab.train.results.git_info", lambda *a, **k: pytest.fail("read git at the end")
    )
    obj = _read(train(_smoke(tmp_path, "train.max_steps=2", "train.eval_every=2")))
    assert (obj["git_commit"], obj["git_dirty"]) == ("c0ffee", True)
    assert calls == [1]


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


def test_smoke_history_has_train_seconds(tmp_path: Path) -> None:
    obj = _read(train(_smoke(tmp_path, "train.max_steps=6", "train.eval_every=2")))
    validate_run_result(obj)
    history = obj["metrics"]["history"]
    assert [h["step"] for h in history] == [0, 2, 4, 6]
    assert history[0]["train_seconds"] is None
    seconds = [h["train_seconds"] for h in history[1:]]
    assert all(isinstance(s, float) and s > 0 for s in seconds)
    assert seconds == sorted(set(seconds))  # strictly increasing
    assert seconds[-1] <= obj["metrics"]["tokens_seen"] / obj["metrics"]["train_tokens_per_s"]
    assert obj["metrics"]["device_name"] is None  # cpu


def test_train_uses_the_git_info_it_is_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "attnlab.train.loop.git_info", lambda *a, **k: pytest.fail("read git instead of using it")
    )
    cfg = _smoke(tmp_path, "train.max_steps=2", "train.eval_every=2")
    obj = _read(train(cfg, git={"commit": "abc", "dirty": False}))
    assert (obj["git_commit"], obj["git_dirty"]) == ("abc", False)
