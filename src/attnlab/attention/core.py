"""Masks and the reference softmax attention every softmax-based mixer builds on.

``softmax_attention`` is deliberately written the long way (explicit scores, explicit
softmax) so a reader can see each step; PyTorch's fused kernel is available as an optional
fast path and is tested against it.

Shapes: ``q [B, H, Tq, d]``, ``k, v [B, H_kv, Tk, d]`` with ``H`` a multiple of ``H_kv``.
"""

from __future__ import annotations

from typing import Literal, overload

import torch
import torch.nn.functional as F
from torch import Tensor


def build_mask(
    q_pos: Tensor, k_pos: Tensor, *, window: int | None = None, n_sink: int = 0
) -> Tensor:
    """Boolean ``[Tq, Tk]`` mask, True where query ``q`` may attend to key ``k``.

    Causal (``k <= q``); with ``window`` also local (``q - k < window``) except that keys at
    absolute positions ``k < n_sink`` stay visible (attention sinks).
    """
    q = q_pos[:, None]
    k = k_pos[None, :]
    allowed = k <= q
    if window is not None:
        allowed = allowed & ((q - k < window) | (k < n_sink))
    return allowed


@overload
def softmax_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    mask: Tensor | None,
    bias: Tensor | None = ...,
    scale: float | None = ...,
    sink_logit: Tensor | None = ...,
    return_weights: Literal[False] = ...,
    impl: Literal["reference", "sdpa"] = ...,
) -> Tensor: ...
@overload
def softmax_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    mask: Tensor | None,
    bias: Tensor | None = ...,
    scale: float | None = ...,
    sink_logit: Tensor | None = ...,
    return_weights: Literal[True],
    impl: Literal["reference", "sdpa"] = ...,
) -> tuple[Tensor, Tensor]: ...
def softmax_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    mask: Tensor | None,
    bias: Tensor | None = None,
    scale: float | None = None,
    sink_logit: Tensor | None = None,
    return_weights: bool = False,
    impl: Literal["reference", "sdpa"] = "reference",
) -> Tensor | tuple[Tensor, Tensor]:
    """Scaled dot-product attention with grouped KV heads, bias, a sink and exact masking.

    Args:
        mask: bool, True = may attend; any shape broadcastable to ``[B, H, Tq, Tk]``
            (``[Tq, Tk]``, per-head ``[H, Tq, Tk]`` or ``[B, H, Tq, Tk]``). ``None`` allows all.
        bias: added to the scaled logits (already in logit units).
        scale: logit scale, default ``d ** -0.5``.
        sink_logit: ``[H]``; adds ``exp(b_h)`` to the softmax denominator without a value, so
            a head can attend to "nothing". Rows then sum to less than one.
        return_weights: also return the ``[B, H, Tq, Tk]`` attention weights.
        impl: ``"reference"`` or ``"sdpa"`` (PyTorch's fused kernel; only without ``bias``,
            ``sink_logit`` and ``return_weights``; fully masked rows are zeroed after the call).

    Query head ``h`` reads KV head ``h // (H // H_kv)``. A row with no allowed key outputs
    exactly zero (no NaN, finite gradients); the tests check this for both implementations on
    CPU, and ``impl="sdpa"`` on CUDA is not verified yet. With ``impl="reference"`` the softmax
    runs in at least float32; the fused kernel picks its own accumulation precision.
    """
    n_heads, n_kv_heads = q.shape[1], k.shape[1]
    if n_heads % n_kv_heads != 0:
        raise ValueError(f"n_heads={n_heads} must be a multiple of n_kv_heads={n_kv_heads}")
    if n_heads != n_kv_heads:
        group = n_heads // n_kv_heads
        k = k.repeat_interleave(group, dim=1)
        v = v.repeat_interleave(group, dim=1)
    if scale is None:
        scale = q.shape[-1] ** -0.5

    if impl == "sdpa":
        if bias is not None or sink_logit is not None or return_weights:
            raise ValueError("impl='sdpa' does not support bias, sink_logit or return_weights")
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)
        if mask is not None:
            out = out.masked_fill(~mask.any(dim=-1, keepdim=True), 0.0)
        return out

    # Autocast would run these matmuls in bf16/fp16, which cannot hold the masking value and
    # would break the float32 softmax promised above, so the reference path opts out.
    with torch.autocast(device_type=q.device.type, enabled=False):
        compute = torch.promote_types(q.dtype, torch.float32)
        scores = (q.to(compute) @ k.to(compute).transpose(-1, -2)) * scale
        if bias is not None:
            scores = scores + bias.to(compute)
        if mask is not None:
            # A large finite value, not -inf: a fully masked row then softmaxes to a uniform row
            # (no NaN) which the multiplication by `mask` below zeroes exactly.
            scores = scores.masked_fill(~mask, torch.finfo(compute).min)
        if sink_logit is not None:
            sink = sink_logit.to(compute).view(1, -1, 1, 1).expand(*scores.shape[:-1], 1)
            weights = torch.softmax(torch.cat([scores, sink], dim=-1), dim=-1)[..., :-1]
        else:
            weights = torch.softmax(scores, dim=-1)
        if mask is not None:
            weights = weights * mask
        out = (weights @ v.to(compute)).to(q.dtype)
        if return_weights:
            return out, weights.to(q.dtype)
        return out
