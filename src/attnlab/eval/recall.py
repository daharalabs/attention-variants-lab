"""Recall scorers: multi-query associative recall (MQAR) and passkey retrieval accuracy.

Both ask whether a model can look up something it read earlier, the job attention exists for,
and both return an accuracy in ``[0, 1]`` rather than a loss, so a mechanism that cannot recall
reads as chance (or zero), not as a slightly worse perplexity.

* :func:`mqar_accuracy` scores batches the caller supplies (from
  :class:`~attnlab.data.synthetic.MQARBatches` or :func:`~attnlab.data.synthetic.make_mqar`),
  so the end-of-run recall column of E1 and the width and key-value-pair sweeps of E5 share
  one function. Only the labelled (answer) positions count.
* :func:`passkey_accuracy` builds passkey prompts of given lengths and needle depths, decodes
  greedily and counts a trial as correct when the generated tokens equal the answer's tokens
  exactly.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import Literal

import numpy as np
import torch
from torch import Tensor

from attnlab.data.synthetic import IGNORE_INDEX, make_passkey
from attnlab.eval.metrics import evaluating
from attnlab.models.decoder import DecoderLM


def mqar_accuracy(
    model: DecoderLM,
    batches: Iterable[tuple[Tensor, Tensor]],
    *,
    autocast_dtype: torch.dtype | None = None,
) -> float:
    """Fraction of answer positions where the model's argmax is the bound value.

    ``batches`` yields ``(inputs, targets)`` pairs in the layout of
    :func:`~attnlab.data.synthetic.make_mqar`; positions whose target is ``-100`` are not
    scored. The model is put in eval mode with gradients off and restored afterwards. With
    ``autocast_dtype`` the forward pass runs under ``torch.autocast``.

    Raises:
        ValueError: no position in ``batches`` is labelled (there is nothing to score).
    """
    device = next(model.parameters()).device
    correct = torch.zeros((), dtype=torch.int64, device=device)
    labelled = torch.zeros((), dtype=torch.int64, device=device)
    with evaluating(model):
        for x, y in batches:
            x, y = x.to(device), y.to(device)
            with torch.autocast(
                device_type=device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None
            ):
                logits = model(x).logits
            mask = y != IGNORE_INDEX
            correct += ((logits.argmax(dim=-1) == y) & mask).sum()
            labelled += mask.sum()
    n_labelled = int(labelled.item())
    if n_labelled == 0:
        raise ValueError("no labelled positions to score: every target is -100")
    return int(correct.item()) / n_labelled


def passkey_accuracy(
    model: DecoderLM,
    encode: Callable[[str], list[int]],
    lengths: Sequence[int],
    depths: Sequence[float],
    *,
    n_trials: int = 5,
    seed: int = 0,
    passkeys: Sequence[int] | None = None,
    on_error: Literal["raise", "record"] = "raise",
) -> list[dict[str, float | int | str | None]]:
    """Greedy passkey-retrieval accuracy for every (length, depth) cell.

    For each cell, ``n_trials`` prompts are built with
    :func:`~attnlab.data.synthetic.make_passkey` (needle at ``depth`` of a prompt of about
    ``length`` tokens) and the model continues each greedily for as many tokens as the encoded
    answer has. A trial is correct when the continuation equals ``encode(answer)`` token for
    token. The passkeys are 5-digit integers drawn once from ``seed`` (or given as ``passkeys``;
    then ``n_trials`` is ``len(passkeys)``) and are the same in every cell, so cells differ
    only in length and depth. Lengths are not capped here: a positional scheme with a length
    limit (a learned table, say) raises its own ``ValueError`` from ``generate``.

    ``on_error`` says what a ``ValueError`` in a cell does (only ``ValueError``, so real bugs
    stay loud). ``"raise"`` (the default) re-raises it as a ``ValueError`` naming the cell's
    length and depth, so a failure no longer hides which cell it came from; the rows computed
    so far are lost. ``"record"`` keeps the sweep going: the cell's row has
    ``accuracy: None`` and an ``"error"`` entry with the message, so a table can show "n/a"
    for the cells a model cannot run.

    Returns one row ``{"length", "depth", "accuracy", "n_trials"}`` per cell (plus ``"error"``
    for a recorded failure), in ``lengths`` x ``depths`` order (all depths of the first
    length, then the next length).
    """
    if on_error not in ("raise", "record"):
        raise ValueError(f"on_error must be 'raise' or 'record', got {on_error!r}")
    if passkeys is None:
        if n_trials < 1:
            raise ValueError(f"n_trials must be at least 1, got {n_trials}")
        drawn = np.random.default_rng(seed).integers(10_000, 100_000, size=n_trials)
        keys = [int(k) for k in drawn]
    else:
        keys = [int(k) for k in passkeys]
        if not keys:
            raise ValueError("passkeys must not be empty")
    device = next(model.parameters()).device
    rows: list[dict[str, float | int | str | None]] = []
    with evaluating(model):
        for length in lengths:
            for depth in depths:
                correct = 0
                try:
                    for key in keys:
                        ids, answer = make_passkey(encode, length, depth, key)
                        expected = encode(answer)
                        prompt = torch.tensor([ids], dtype=torch.int64, device=device)
                        out = model.generate(prompt, max_new_tokens=len(expected))
                        correct += int(out[0, len(ids) :].tolist() == expected)
                except ValueError as err:
                    if on_error == "raise":
                        raise ValueError(
                            f"passkey cell length={length}, depth={depth}: {err}"
                        ) from err
                    rows.append(
                        {
                            "length": length,
                            "depth": depth,
                            "accuracy": None,
                            "n_trials": len(keys),
                            "error": str(err),
                        }
                    )
                    continue
                rows.append(
                    {
                        "length": length,
                        "depth": depth,
                        "accuracy": correct / len(keys),
                        "n_trials": len(keys),
                    }
                )
    return rows
