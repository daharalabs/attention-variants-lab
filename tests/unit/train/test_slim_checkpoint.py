"""``slim_checkpoint``: a finished run's checkpoint cut down to what evaluation reads."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

import attnlab.attention  # noqa: F401  (imports every mixer module, which registers it)
from attnlab.models.config import ModelConfig
from attnlab.models.decoder import DecoderLM
from attnlab.train.checkpoint import (
    load_checkpoint,
    restore_training,
    save_checkpoint,
    slim_checkpoint,
)
from attnlab.train.config import DataConfig, OptimConfig, RunConfig, TrainConfig

pytestmark = pytest.mark.unit

MODEL = ModelConfig(vocab_size=64, d_model=32, n_layers=2, n_heads=4)


def _full_checkpoint(path: Path) -> DecoderLM:
    """A checkpoint of a tiny model after one AdamW step, so the optimiser holds its moments."""
    cfg = RunConfig(
        experiment="exp",
        run="r0",
        seed=0,
        model=MODEL,
        data=DataConfig(data_dir="data", seq_len=16, batch_size=2),
        optim=OptimConfig(),
        train=TrainConfig(max_steps=2, eval_every=1, eval_batches=1),
    )
    torch.manual_seed(0)
    model = DecoderLM(MODEL)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model(torch.arange(16).reshape(1, 16)).logits.sum().backward()
    optimizer.step()
    loop_state = {"history": [{"step": 1}]}
    save_checkpoint(path, model=model, optimizer=optimizer, step=1, cfg=cfg, loop_state=loop_state)
    return model.eval()


def test_a_slimmed_checkpoint_still_loads_for_evaluation(tmp_path: Path) -> None:
    path = tmp_path / "final.pt"
    trained = _full_checkpoint(path)
    full_size = path.stat().st_size

    assert slim_checkpoint(path) is True
    blob = torch.load(path, weights_only=True)
    assert set(blob) == {"model", "step", "config"}  # no optimiser, no loop state
    assert path.stat().st_size < 0.5 * full_size
    assert [p.name for p in tmp_path.iterdir()] == ["final.pt"]  # no temporary file left

    rebuilt = DecoderLM(ModelConfig.from_dict(blob["config"]["model"])).eval()
    step, saved = load_checkpoint(path, model=rebuilt)
    assert (step, saved["run"]) == (1, "r0")
    tokens = torch.arange(16).reshape(1, 16)
    with torch.no_grad():
        assert torch.equal(rebuilt(tokens).logits, trained(tokens).logits)


def test_slimming_twice_changes_nothing(tmp_path: Path) -> None:
    path = tmp_path / "final.pt"
    _full_checkpoint(path)
    slim_checkpoint(path)
    before = path.read_bytes()
    assert slim_checkpoint(path) is False
    assert path.read_bytes() == before


def test_a_failed_rewrite_keeps_the_full_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "final.pt"
    _full_checkpoint(path)
    before = path.read_bytes()

    def disk_full(obj: object, target: Path) -> None:
        Path(target).write_bytes(b"half")
        raise OSError("No space left on device")

    monkeypatch.setattr(torch, "save", disk_full)
    with pytest.raises(OSError, match="No space left"):
        slim_checkpoint(path)
    assert path.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["final.pt"]


def test_resuming_from_a_slimmed_checkpoint_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "final.pt"
    _full_checkpoint(path)
    slim_checkpoint(path)
    model = DecoderLM(MODEL)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    with pytest.raises(ValueError, match="holds no optimiser state"):
        restore_training(path, model=model, optimizer=optimizer)
