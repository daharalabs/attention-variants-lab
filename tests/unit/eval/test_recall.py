"""Tests for the recall scorers: MQAR accuracy and passkey accuracy."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from attnlab.data.synthetic import IGNORE_INDEX, make_mqar
from attnlab.eval.recall import mqar_accuracy, passkey_accuracy
from attnlab.models.config import ModelConfig
from attnlab.models.decoder import DecoderLM

pytestmark = pytest.mark.unit

VOCAB = 64


def _encode(text: str) -> list[int]:
    """Fake character-level encoder with ids below the toy vocabulary."""
    return [ord(c) % VOCAB for c in text]


def _batches(n: int = 2) -> list[tuple[Tensor, Tensor]]:
    return [make_mqar(4, 32, 4, VOCAB, seed=i) for i in range(n)]


class _Stub(nn.Module):
    """A parameterless-in-spirit model: one dummy parameter gives it a device."""

    def __init__(self) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1))


class _Fixed(_Stub):
    """Predicts ``guess`` (token ids, same shape as the input) with certainty."""

    def __init__(self, guess: Tensor) -> None:
        super().__init__()
        self.guess = guess

    def forward(self, x: Tensor) -> Any:
        return SimpleNamespace(logits=F.one_hot(self.guess, VOCAB).float())


def _guess(y: Tensor, wrong_rows: Tensor | None = None) -> Tensor:
    """The true answer at labelled positions (a wrong one on ``wrong_rows``), 0 elsewhere.

    Token 0 is never a value, so the unlabelled positions would score if they were counted.
    """
    guess = torch.where(y == IGNORE_INDEX, torch.zeros_like(y), y)
    if wrong_rows is not None:
        guess = torch.where(wrong_rows[:, None] & (y != IGNORE_INDEX), (guess + 1) % VOCAB, guess)
    return guess


class _AlwaysZero(_Stub):
    """Always predicts token 0, which is never an MQAR value (values are >= vocab // 2)."""

    def forward(self, x: Tensor) -> Any:
        logits = torch.zeros(*x.shape, VOCAB)
        logits[..., 0] = 1.0
        return SimpleNamespace(logits=logits)


def test_mqar_accuracy_oracle_is_one() -> None:
    x, y = _batches(1)[0]
    assert mqar_accuracy(_Fixed(_guess(y)), [(x, y)]) == 1.0  # type: ignore[arg-type]


def test_mqar_accuracy_never_right_is_zero() -> None:
    assert mqar_accuracy(_AlwaysZero(), _batches()) == 0.0  # type: ignore[arg-type]


def test_mqar_accuracy_counts_labelled_positions_only() -> None:
    x, y = _batches(1)[0]
    odd_rows = torch.arange(y.shape[0]) % 2 == 1  # same label count in every row
    model = _Fixed(_guess(y, wrong_rows=odd_rows))
    assert mqar_accuracy(model, [(x, y)]) == pytest.approx(0.5)  # type: ignore[arg-type]


def test_mqar_accuracy_needs_labels() -> None:
    x = torch.zeros(2, 8, dtype=torch.int64)
    y = torch.full((2, 8), IGNORE_INDEX, dtype=torch.int64)
    with pytest.raises(ValueError, match="labelled"):
        mqar_accuracy(_AlwaysZero(), [(x, y)])  # type: ignore[arg-type]


def test_mqar_accuracy_restores_training_mode() -> None:
    model = _AlwaysZero()
    model.train()
    mqar_accuracy(model, _batches(1))  # type: ignore[arg-type]
    assert model.training


class _Echo(_Stub):
    """A stub with ``generate`` that continues every prompt with a fixed token string."""

    def __init__(self, continuation: list[int]) -> None:
        super().__init__()
        self.continuation = continuation
        self.prompts: list[int] = []

    def generate(self, idx: Tensor, max_new_tokens: int) -> Tensor:
        assert max_new_tokens == len(self.continuation)
        self.prompts.append(idx.shape[1])
        tail = torch.tensor([self.continuation], dtype=idx.dtype)
        return torch.cat([idx, tail], dim=1)


def test_passkey_accuracy_counts_matching_trials() -> None:
    # Always answers " 12345": right for passkey 12345, wrong for 54321.
    model = _Echo(_encode(" 12345"))
    rows = passkey_accuracy(
        model,  # type: ignore[arg-type]
        _encode,
        lengths=[160, 224],
        depths=[0.0, 0.5],
        passkeys=[12345, 54321],
    )
    assert [(r["length"], r["depth"]) for r in rows] == [
        (160, 0.0),
        (160, 0.5),
        (224, 0.0),
        (224, 0.5),
    ]
    assert all(r["accuracy"] == 0.5 and r["n_trials"] == 2 for r in rows)
    assert len(model.prompts) == 8
    assert all(n <= 224 for n in model.prompts)


def test_passkey_accuracy_default_passkeys_are_five_digits_and_shared_by_cells() -> None:
    seen: list[str] = []

    class _Spy(_Echo):
        def generate(self, idx: Tensor, max_new_tokens: int) -> Tensor:
            seen.append("".join(chr(int(t)) for t in idx[0]))
            return super().generate(idx, max_new_tokens)

    # The char encoder maps ids mod 64, so decode digits back through a lossless encoder instead.
    def encode(text: str) -> list[int]:
        return [ord(c) for c in text]

    spy = _Spy(encode(" 12345"))
    passkey_accuracy(spy, encode, lengths=[200, 240], depths=[0.5], n_trials=3, seed=4)  # type: ignore[arg-type]
    keys = [s.split("The pass key is ")[1][:5] for s in seen]
    assert all(k.isdigit() and 10000 <= int(k) <= 99999 for k in keys)
    assert keys[:3] == keys[3:]  # the same three passkeys in every cell
    assert len(set(keys[:3])) == 3
    # Another seed gives other passkeys; the same seed repeats them.
    seen.clear()
    passkey_accuracy(spy, encode, lengths=[200], depths=[0.5], n_trials=3, seed=4)  # type: ignore[arg-type]
    assert [s.split("The pass key is ")[1][:5] for s in seen] == keys[:3]


def test_passkey_accuracy_runs_on_a_tiny_model() -> None:
    torch.manual_seed(0)
    model = DecoderLM(
        ModelConfig(
            vocab_size=VOCAB, d_model=32, n_layers=2, n_heads=4, head_dim=8, max_seq_len=256
        )
    )
    model.train()
    rows = passkey_accuracy(model, _encode, lengths=[160], depths=[0.0, 1.0], n_trials=2)
    assert len(rows) == 2
    assert all(0.0 <= cast(float, r["accuracy"]) <= 1.0 and r["n_trials"] == 2 for r in rows)
    assert model.training  # the mode the caller had is restored


class _ShortTable(_Echo):
    """Like a learned position table: ``generate`` fails for prompts longer than 200 tokens."""

    def generate(self, idx: Tensor, max_new_tokens: int) -> Tensor:
        if idx.shape[1] > 200:
            raise ValueError(f"position {idx.shape[1]} exceeds learned table length 200")
        return super().generate(idx, max_new_tokens)


def _as_lm(stub: nn.Module) -> DecoderLM:
    """The stubs stand in for a ``DecoderLM`` (``generate`` and a device are all that is used)."""
    return cast(DecoderLM, stub)


def test_passkey_accuracy_raise_names_the_cell() -> None:
    model = _as_lm(_ShortTable(_encode(" 12345")))
    with pytest.raises(ValueError, match=r"length=224, depth=0\.5.*exceeds learned table"):
        passkey_accuracy(model, _encode, lengths=[160, 224], depths=[0.5], passkeys=[12345])


def test_passkey_accuracy_record_keeps_the_sweep_going() -> None:
    model = _as_lm(_ShortTable(_encode(" 12345")))
    rows = passkey_accuracy(
        model,
        _encode,
        lengths=[160, 224, 256],
        depths=[0.0, 0.5],
        passkeys=[12345, 54321],
        on_error="record",
    )
    assert [(r["length"], r["depth"]) for r in rows] == [
        (160, 0.0),
        (160, 0.5),
        (224, 0.0),
        (224, 0.5),
        (256, 0.0),
        (256, 0.5),
    ]
    ok, failed = rows[:2], rows[2:]
    assert all(r["accuracy"] == 0.5 and "error" not in r for r in ok)
    for r in failed:
        assert r["accuracy"] is None and r["n_trials"] == 2
        assert "exceeds learned table length 200" in str(r["error"])


def test_passkey_accuracy_rejects_an_unknown_on_error() -> None:
    model = _as_lm(_Echo(_encode(" 1")))
    with pytest.raises(ValueError, match="on_error"):
        passkey_accuracy(
            model,
            _encode,
            lengths=[160],
            depths=[0.5],
            on_error="ignore",  # type: ignore[arg-type]
        )
