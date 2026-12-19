"""Building blocks of the decoder: RMSNorm, the SwiGLU feed-forward and the pre-norm block.

Everything is bias-free. A :class:`Block` is ``x + mixer(norm1(x))`` followed by
``x + ffn(norm2(x))``: the norm sits *before* each sub-layer so the residual stream stays an
un-normalised running sum, which trains stably without warm-up tricks at this depth.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

import attnlab.attention  # noqa: F401  (imports every mixer module, which registers it)
from attnlab.attention.base import MixerConfig
from attnlab.attention.cache import Cache
from attnlab.attention.registry import build_mixer
from attnlab.models.config import LayerSpec, ModelConfig
from attnlab.positional.base import PositionalScheme


class RMSNorm(nn.Module):
    """``x / sqrt(mean(x^2) + eps) * g``: scale by the root-mean-square, learned gain, no bias.

    The statistic is computed in float32 (float64 stays float64) and the result is cast back
    to the input dtype, so bf16 activations do not lose the small sums.
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        compute = torch.promote_types(x.dtype, torch.float32)
        xf = x.to(compute)
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    """Feed-forward ``W_2(silu(W_1 x) * W_3 x)``: a SiLU-gated linear unit, no biases."""

    def __init__(self, d_model: int, hidden: int) -> None:
        super().__init__()
        self.W_1 = nn.Linear(d_model, hidden, bias=False)
        self.W_2 = nn.Linear(hidden, d_model, bias=False)
        self.W_3 = nn.Linear(d_model, hidden, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.W_2(F.silu(self.W_1(x)) * self.W_3(x))


class Block(nn.Module):
    """One pre-norm decoder layer holding the mixer its :class:`LayerSpec` names."""

    def __init__(
        self, cfg: ModelConfig, spec: LayerSpec, pos: PositionalScheme, layer_idx: int
    ) -> None:
        super().__init__()
        mixer_cfg = MixerConfig(
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            n_kv_heads=cfg.resolved_n_kv_heads(),
            head_dim=cfg.resolved_head_dim(),
            n_layers=cfg.n_layers,
            max_seq_len=cfg.max_seq_len,
        )
        self.norm1 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.mixer = build_mixer(spec.mixer, mixer_cfg, pos, layer_idx, **spec.mixer_kwargs)
        self.norm2 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ffn = SwiGLU(cfg.d_model, cfg.resolved_ffn_hidden())

    def forward(
        self, x: Tensor, positions: Tensor, cache: Cache | None = None
    ) -> tuple[Tensor, Cache | None]:
        y, cache = self.mixer(self.norm1(x), positions, cache)
        x = x + y
        return x + self.ffn(self.norm2(x)), cache
