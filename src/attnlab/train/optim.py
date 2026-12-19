"""AdamW with selective weight decay, and the warmup + cosine learning-rate schedule."""

from __future__ import annotations

import math

import torch
from torch import nn

from attnlab.train.config import OptimConfig


def build_optimizer(model: nn.Module, cfg: OptimConfig) -> torch.optim.AdamW:
    """AdamW that decays matrices only.

    Parameters with two or more dimensions (projections, embeddings) get ``cfg.weight_decay``;
    one-dimensional and scalar parameters (RMSNorm gains, attention sink logits) get none:
    shrinking a gain towards zero fights the normalisation instead of regularising it. A tied
    embedding is one parameter and appears once.
    """
    decay: list[nn.Parameter] = []
    plain: list[nn.Parameter] = []
    for param in model.parameters():  # parameters() already yields a tied weight once
        if param.requires_grad:
            (decay if param.ndim >= 2 else plain).append(param)
    groups: list[dict[str, object]] = []
    if decay:
        groups.append({"params": decay, "weight_decay": cfg.weight_decay})
    if plain:
        groups.append({"params": plain, "weight_decay": 0.0})
    return torch.optim.AdamW(groups, lr=cfg.lr, betas=cfg.betas)


def lr_at(
    step: int, *, base_lr: float, warmup_steps: int, max_steps: int, min_lr_ratio: float
) -> float:
    """Learning rate of update ``step`` (0-indexed): linear warmup, then cosine decay.

    For ``step < warmup_steps`` it is ``base_lr * (step + 1) / warmup_steps``, so the first
    update already moves (a rate of zero would waste it) and the last warmup step reaches
    ``base_lr``. After that it is
    ``min + 0.5 * (base_lr - min) * (1 + cos(pi * progress))`` with ``min = min_lr_ratio *
    base_lr`` and ``progress = (step - warmup_steps) / (max_steps - warmup_steps)`` clamped to
    ``[0, 1]``: ``base_lr`` at the end of warmup, ``min`` at ``max_steps`` and beyond. If there
    is no decay window (``warmup_steps >= max_steps``) the schedule is at ``min`` once warmup
    ends.
    """
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    floor = min_lr_ratio * base_lr
    window = max_steps - warmup_steps
    progress = 1.0 if window <= 0 else min(max((step - warmup_steps) / window, 0.0), 1.0)
    return floor + 0.5 * (base_lr - floor) * (1.0 + math.cos(math.pi * progress))
