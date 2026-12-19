"""Tests for the evaluation metrics: validation loss and loss by position."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor

from attnlab.data.loader import TokenShardLoader
from attnlab.data.synthetic import IGNORE_INDEX
from attnlab.eval.metrics import loss_by_position, validation_loss
from attnlab.models.config import ModelConfig
from attnlab.models.decoder import DecoderLM

pytestmark = pytest.mark.unit

FIXTURE_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "tiny_corpus"


def _tiny_model(**overrides: object) -> DecoderLM:
    base: dict[str, object] = {
        "vocab_size": 64,
        "d_model": 32,
        "n_layers": 2,
        "n_heads": 4,
        "head_dim": 8,
        "max_seq_len": 64,
    }
    torch.manual_seed(0)
    return DecoderLM(ModelConfig(**{**base, **overrides}))  # type: ignore[arg-type]


def _batch(rows: int, length: int, seed: int) -> tuple[Tensor, Tensor]:
    gen = torch.Generator().manual_seed(seed)
    tokens = torch.randint(0, 64, (rows, length + 1), generator=gen)
    return tokens[:, :-1], tokens[:, 1:]


def test_validation_loss_matches_manual_ce() -> None:
    model = _tiny_model()
    # Different batch shapes: a plain mean of per-batch means would give a different number.
    batches = [_batch(2, 5, seed=1), _batch(3, 11, seed=2)]
    total, count = 0.0, 0
    with torch.no_grad():
        for x, y in batches:
            logits = model(x).logits
            total += F.cross_entropy(logits.reshape(-1, 64), y.reshape(-1), reduction="sum").item()
            count += y.numel()
    assert validation_loss(model, iter(batches)) == pytest.approx(total / count, abs=1e-6)
    per_batch_mean = sum(
        F.cross_entropy(model(x).logits.reshape(-1, 64), y.reshape(-1)).item() for x, y in batches
    ) / len(batches)
    assert abs(per_batch_mean - total / count) > 1e-4  # the weighting is what the test pins


def test_validation_loss_counts_only_labelled_positions() -> None:
    model = _tiny_model()
    x, y = _batch(2, 6, seed=3)
    y = y.clone()
    keep = torch.zeros_like(y, dtype=torch.bool)
    keep[0, 1] = keep[1, 4] = keep[1, 5] = True  # three labelled positions
    y[~keep] = IGNORE_INDEX
    with torch.no_grad():
        logits = model(x).logits
    picked = F.cross_entropy(logits[keep], y[keep], reduction="sum").item()
    expected = picked / 3
    got = validation_loss(model, iter([(x, y)]))
    assert got == pytest.approx(expected, abs=1e-6)
    assert abs(got - picked / y.numel()) > 1e-3  # dividing by every position gives another number
    # A second batch with different label counts is weighted by labelled positions, too.
    x2, y2 = _batch(2, 6, seed=4)
    y2 = y2.clone()
    y2[:, :-1] = IGNORE_INDEX  # one label per row: two in all
    with torch.no_grad():
        picked2 = F.cross_entropy(model(x2).logits.reshape(-1, 64), y2.reshape(-1), reduction="sum")
    both = validation_loss(model, iter([(x, y), (x2, y2)]))
    assert both == pytest.approx((picked + picked2.item()) / 5, abs=1e-6)


def test_validation_loss_with_no_labels_raises() -> None:
    x, y = _batch(2, 5, seed=1)
    with pytest.raises(ValueError, match="no labelled"):
        validation_loss(_tiny_model(), iter([(x, torch.full_like(y, IGNORE_INDEX))]))


def test_validation_loss_rejects_empty_iterator() -> None:
    with pytest.raises(ValueError, match="no validation batches"):
        validation_loss(_tiny_model(), iter([]))


@pytest.mark.parametrize("start_in_train_mode", [True, False])
def test_validation_loss_restores_mode_and_skips_grad(start_in_train_mode: bool) -> None:
    model = _tiny_model()
    model.train(start_in_train_mode)
    x, y = _batch(2, 7, seed=3)
    validation_loss(model, [(x, y)])
    assert model.training is start_in_train_mode
    assert all(p.grad is None for p in model.parameters())
    with pytest.raises(ValueError, match="no validation batches"):
        validation_loss(model, [])
    assert model.training is start_in_train_mode  # restored even when it raises


def test_validation_loss_autocast_bf16_close_to_fp32() -> None:
    model = _tiny_model()
    batches = [_batch(2, 9, seed=4)]
    full = validation_loss(model, batches)
    low = validation_loss(model, batches, autocast_dtype=torch.bfloat16)
    assert low == pytest.approx(full, abs=5e-2)


def test_validation_loss_on_fixture_val_split() -> None:
    model = _tiny_model(vocab_size=50257, max_seq_len=64)
    loader = TokenShardLoader(FIXTURE_DIR, "val", batch_size=8, seq_len=64, seed=0)
    loss = validation_loss(model, loader.val_batches(None))
    # An untrained model is close to uniform: loss near ln(vocab).
    assert loss == pytest.approx(torch.log(torch.tensor(50257.0)).item(), abs=0.5)


def test_loss_by_position_mean_equals_validation_loss() -> None:
    model = _tiny_model()
    x, y = _batch(4, 12, seed=5)
    tokens = torch.cat([x, y[:, -1:]], dim=1)  # [N, T + 1]
    per_position = loss_by_position(model, tokens)
    assert per_position.shape == (12,)
    assert per_position.mean().item() == pytest.approx(validation_loss(model, [(x, y)]), abs=1e-6)


def test_loss_by_position_matches_manual_ce() -> None:
    model = _tiny_model()
    x, y = _batch(3, 6, seed=6)
    tokens = torch.cat([x, y[:, -1:]], dim=1)
    with torch.no_grad():
        logits = model(x).logits
    manual = torch.stack(
        [F.cross_entropy(logits[:, t], y[:, t]) for t in range(6)]
    )  # mean over the rows at each position
    torch.testing.assert_close(loss_by_position(model, tokens), manual, atol=1e-6, rtol=0)


def test_loss_by_position_beyond_training_length_and_restores_mode() -> None:
    model = _tiny_model(max_seq_len=16)  # RoPE has no length limit
    model.train()
    tokens = torch.randint(0, 64, (2, 41), generator=torch.Generator().manual_seed(7))
    per_position = loss_by_position(model, tokens)
    assert per_position.shape == (40,)
    assert torch.isfinite(per_position).all()
    assert model.training is True
