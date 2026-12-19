"""A causal depthwise convolution with a decode state: the "short convolution" of recurrent mixers.

Problem answered. A linear-attention state is written one token at a time from that token's
key and value alone, so a pure recurrence has no cheap way to see its immediate neighbours
(the previous word of a bigram). The Mamba and DeltaNet families put a tiny convolution
(kernel 4) over the projected inputs before the recurrence, so each write already mixes the
last few tokens. (GLA's own block has none; the DeltaNet paper adds one to GLA only as an
ablation.)

Cost introduced. A few extra parameters, and a second kind of decode state: the last
``K - 1`` inputs of every channel must be kept next to the matrix state so that stepping one
token at a time reproduces the full forward exactly.

Each channel has its own ``K`` taps (depthwise, no bias); tap ``K - 1`` multiplies the current
token and tap ``0`` the token ``K - 1`` steps back. Nothing from the future is ever read.

Notes: ``knowledge_base/notes/deltanet.md`` (the short convolution on q, k, v); the
DeltaNet-family mixers use this module.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class ShortConv(nn.Module):
    """Causal depthwise ``Conv1d`` over time, no bias, with an optional decode state.

    ``forward(x [B, T, C], state)`` returns ``(y [B, T, C], new_state [B, C, K - 1])``.
    ``state`` is the last ``K - 1`` inputs seen so far (``None`` means zeros, the start of a
    sequence); ``new_state`` is the same after consuming ``x``, in ``x``'s dtype.
    """

    def __init__(self, channels: int, kernel_size: int = 4) -> None:
        super().__init__()
        if kernel_size < 1:
            raise ValueError(f"kernel_size must be a positive integer, got {kernel_size}")
        self.channels = channels
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(
            channels, channels, kernel_size, groups=channels, bias=False, padding=0
        )

    def forward(self, x: Tensor, state: Tensor | None = None) -> tuple[Tensor, Tensor]:
        k_minus_1 = self.kernel_size - 1
        xt = x.transpose(1, 2)  # [B, C, T]
        if state is None:
            state = xt.new_zeros(xt.shape[0], self.channels, k_minus_1)
        padded = torch.cat([state.to(xt.dtype), xt], dim=-1)  # [B, C, K - 1 + T]
        y = self.conv(padded).transpose(1, 2)
        return y, padded[..., padded.shape[-1] - k_minus_1 :].contiguous()
