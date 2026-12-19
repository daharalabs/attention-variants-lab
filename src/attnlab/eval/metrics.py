"""Loss-based evaluation: validation loss and loss by position.

Both helpers put the model in eval mode, switch gradients off and restore the mode the
caller had, so they are safe to call in the middle of training. Loss is cross-entropy in
nats per token; perplexity is ``exp`` of it.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch import Tensor

from attnlab.models.decoder import DecoderLM


@contextmanager
def evaluating(model: DecoderLM) -> Iterator[None]:
    """Eval mode and no gradients inside the block; the previous mode is restored after it."""
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            yield
    finally:
        model.train(was_training)


def validation_loss(
    model: DecoderLM,
    batches: Iterable[tuple[Tensor, Tensor]],
    *,
    autocast_dtype: torch.dtype | None = None,
) -> float:
    """Token-weighted mean cross-entropy of ``model`` over ``(x, y)`` batches.

    Every target token counts once, so batches of different sizes are weighted by how many
    tokens they hold (a mean of per-batch means would not be). With ``autocast_dtype`` the
    forward pass runs under ``torch.autocast``; the loss itself is summed in float32.

    Raises:
        ValueError: ``batches`` yielded nothing (there is no loss to report).
    """
    device = next(model.parameters()).device
    total = torch.zeros((), dtype=torch.float32, device=device)
    n_tokens = 0
    with evaluating(model):
        for x, y in batches:
            x, y = x.to(device), y.to(device)
            with torch.autocast(
                device_type=device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None
            ):
                logits = model(x).logits
            total += F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]).float(), y.reshape(-1), reduction="sum"
            )
            n_tokens += y.numel()
    if n_tokens == 0:
        raise ValueError("no validation batches")
    return float(total.item() / n_tokens)


def loss_by_position(model: DecoderLM, tokens: Tensor) -> Tensor:
    """Mean cross-entropy at each position, for length-generalisation curves.

    ``tokens`` is ``[N, T + 1]``: row ``i`` gives inputs ``tokens[i, :-1]`` and targets
    ``tokens[i, 1:]``. Returns ``[T]``, the mean over the ``N`` rows at each position. ``T``
    may exceed the training length for any positional scheme without a length limit; the
    whole ``[N, T]`` block goes through the model in one pass, so pick ``N`` to fit memory.
    """
    device = next(model.parameters()).device
    tokens = tokens.to(device)
    x, y = tokens[:, :-1], tokens[:, 1:]
    with evaluating(model):
        logits = model(x).logits
    ce = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]).float(), y.reshape(-1), reduction="none"
    )
    return ce.reshape(y.shape).mean(dim=0)
