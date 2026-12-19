"""AdamW that decays projection weights only, and the warmup + cosine learning-rate schedule."""

from __future__ import annotations

import math

import torch
from torch import nn

from attnlab.positional.base import PositionalScheme
from attnlab.train.config import OptimConfig


def decay_parameter_names(
    model: nn.Module, *, decay_token_embedding: bool
) -> tuple[list[str], list[str]]:
    """Split the parameter names of ``model`` into ``(decayed, not_decayed)`` by role.

    A parameter is decayed if and only if it is

    * the ``weight`` of an ``nn.Linear`` or ``nn.Conv1d`` that is not inside a
      :class:`~attnlab.positional.base.PositionalScheme` (the attention, feed-forward and
      short-convolution projections), or
    * ``tok_emb.weight`` when ``decay_token_embedding`` is true.

    Everything else is not decayed: biases, norm gains, every position table (learned, T5
    bias, Shaw), and every bare ``nn.Parameter`` a mixer registers itself (sink logits,
    differential-attention lambdas, the ``A_log`` and ``dt_bias`` of the delta-rule mixers,
    NSA's compression position tables, CSA's ``B_a`` and ``B_b``). Each name appears once, so
    a tied parameter is listed once, and the two lists together cover
    ``model.named_parameters()`` exactly.
    """
    inside_scheme = {
        id(inner)
        for scheme in model.modules()
        if isinstance(scheme, PositionalScheme)
        for inner in scheme.modules()
    }
    projection_weights = {
        id(module.weight)
        for module in model.modules()
        if isinstance(module, nn.Linear | nn.Conv1d) and id(module) not in inside_scheme
    }
    decayed: list[str] = []
    not_decayed: list[str] = []
    for name, param in model.named_parameters():
        wanted = id(param) in projection_weights or (
            decay_token_embedding and name == "tok_emb.weight"
        )
        (decayed if wanted else not_decayed).append(name)
    return decayed, not_decayed


def build_optimizer(model: nn.Module, cfg: OptimConfig) -> torch.optim.AdamW:
    """AdamW that applies weight decay to projection weights only.

    The rule is :func:`decay_parameter_names`: ``cfg.weight_decay`` goes to the weights of
    linear and convolution projections, and nothing else is decayed. Decay is a pull towards
    zero that regularises a matrix whose entries are free to be small. It would change the
    meaning of a gate, a decay rate or a sink logit (those parameters have a calibrated
    operating point), of a position table (zero means "no positional signal", which is a
    different model, not a simpler one), and of the shared token embedding, which is also the
    output head. The embedding is the one case practitioners disagree on, so it is a
    switch, ``cfg.decay_token_embedding`` (off by default), recorded in the run's config.

    A frozen parameter (``requires_grad=False``) is left out of the optimiser altogether.
    """
    params = dict(model.named_parameters())
    decayed_names, plain_names = decay_parameter_names(
        model, decay_token_embedding=cfg.decay_token_embedding
    )
    decay = [params[n] for n in decayed_names if params[n].requires_grad]
    plain = [params[n] for n in plain_names if params[n].requires_grad]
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
