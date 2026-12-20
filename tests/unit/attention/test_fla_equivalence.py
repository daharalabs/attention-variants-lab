"""GPU equivalence of the chunked kernels with the flash-linear-attention (``fla``) kernels.

Our pure-PyTorch ``*_chunked`` functions in ``attnlab.attention._recurrent`` are the reference;
``fla`` ships fused Triton versions of the same recurrences. These tests run both on random
inputs and require the same outputs and the same final state. They need a CUDA device and the
``gpu`` extra, so they are skipped on CPU and in CI. ``fla`` is imported inside each runner,
never at module level, so collecting this file never needs it.

Written against ``flash-linear-attention`` 0.6.2 (the version pinned in ``uv.lock``). What had
to be matched, read from that release's source:

- Layout. ``fla`` takes ``[B, T, H, d]``; ours is ``[B, H, T, d]``. Every tensor, including
  ``beta`` (``[B, H, T]`` vs ``[B, T, H]``) and the log-decay, is transposed on axes 1 and 2.
- Scale. ``fla`` multiplies the query by ``scale`` (default ``d_k ** -0.5``); our kernels do
  not scale, so every call passes ``scale=1.0``.
- Normalisation. ``chunk_linear_attn`` divides by a running ``q . sum(k)`` unless
  ``normalize=False``; our linear attention has no denominator, so we pass ``normalize=False``.
- Decay is already in log space for both (``log alpha <= 0``); ``use_gate_in_kernel`` stays
  at its default ``False`` so ``g`` is used as given. Beta is used as given
  (``use_beta_sigmoid_in_kernel`` stays ``False``).
- Delta-rule keys are L2-normalised here, because the delta-rule update is only well
  conditioned for unit-norm keys; ``use_qk_l2norm_in_kernel`` stays ``False``.
- ``chunk_delta_rule`` asserts its inputs are not float32, so that kernel is only compared in
  bfloat16.
- Final state is ``[B, H, d_k, d_v]`` on both sides (``state_v_first`` stays ``False``).

Float32 precision. Triton computes float32 ``tl.dot`` in TF32 by default, which ``torch``'s
``allow_tf32`` does not control. Measured on an H100 (issue #29), float32 ``linear_attn``
was off from a float64 run of our kernel by up to 9.3e-3 under TF32 (no decay, so the sums grow)
and by 2.0e-6 with IEEE float32; ours was within 1.7e-6 either way. So this module sets
``TRITON_F32_DEFAULT=ieee`` when imported, before any ``fla`` kernel compiles, and keeps the
float32 tolerance at 1e-3. An explicit value in the environment is left alone.
"""

from __future__ import annotations

import os
from collections.abc import Callable

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor

from attnlab.attention._recurrent import delta_rule_chunked, gated_linear_chunked

pytestmark = [pytest.mark.unit, pytest.mark.gpu]

# Read by Triton when it compiles a kernel, so it must be set before the first fla call.
os.environ.setdefault("TRITON_F32_DEFAULT", "ieee")

B, T, H, D = 2, 128, 2, 64  # D is both d_k and d_v
DEVICE = "cuda"

# (atol, rtol) per input dtype. float32 is the tight check; bf16 allows for the 8-bit mantissa
# of the inputs and of fla's bf16 intermediate products.
TOLERANCE = {torch.float32: (1e-3, 1e-3), torch.bfloat16: (2e-2, 2e-2)}

Result = tuple[Tensor, Tensor]  # (output [B, H, T, d_v] in the input dtype, final state)


def _to_fla(x: Tensor) -> Tensor:
    """``[B, H, T, ...]`` -> ``[B, T, H, ...]`` (also ``[B, H, T]`` -> ``[B, T, H]``)."""
    return x.transpose(1, 2).contiguous()


def _from_fla(o: Tensor) -> Tensor:
    """``fla`` output ``[B, T, H, d_v]`` -> ours ``[B, H, T, d_v]``."""
    return o.transpose(1, 2).contiguous()


def _inputs(dtype: torch.dtype, *, unit_norm: bool) -> dict[str, Tensor]:
    """Random q, k, v, beta and both kinds of log-decay, in our ``[B, H, T, d]`` layout.

    Without decay or delta write the output grows with the number of summed terms, so for the
    non-delta kernels q and k are scaled by ``D ** -0.5`` to keep outputs near 1; the
    tolerances are absolute. The delta-rule family needs unit-norm keys (and gets unit-norm
    queries so outputs stay bounded). The log-decays always stay float32, as in ``fla``'s own
    layers; ours promotes to float32 anyway.
    """
    gen = torch.Generator(device=DEVICE).manual_seed(0)

    def randn(*shape: int) -> Tensor:
        return torch.randn(*shape, generator=gen, device=DEVICE, dtype=torch.float32)

    q, k, v = randn(B, H, T, D), randn(B, H, T, D), randn(B, H, T, D)
    if unit_norm:
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
    else:
        q, k = q * D**-0.5, k * D**-0.5
    return {
        "q": q.to(dtype),
        "k": k.to(dtype),
        "v": v.to(dtype),
        "beta": torch.sigmoid(randn(B, H, T)).to(dtype),
        "decay_scalar": F.logsigmoid(randn(B, H, T)),  # [B, H, T], float32, <= 0
        "decay_channel": F.logsigmoid(randn(B, H, T, D)),  # [B, H, T, d_k], float32, <= 0
    }


def _linear_attn(x: dict[str, Tensor]) -> tuple[Result, Result]:
    from fla.ops.linear_attn import chunk_linear_attn

    ours = gated_linear_chunked(x["q"], x["k"], x["v"])
    o, state = chunk_linear_attn(
        _to_fla(x["q"]),
        _to_fla(x["k"]),
        _to_fla(x["v"]),
        scale=1.0,
        output_final_state=True,
        normalize=False,
    )
    return ours, (_from_fla(o), state)


def _gla(x: dict[str, Tensor]) -> tuple[Result, Result]:
    from fla.ops.gla import chunk_gla

    ours = gated_linear_chunked(x["q"], x["k"], x["v"], log_decay=x["decay_channel"])
    o, state = chunk_gla(
        _to_fla(x["q"]),
        _to_fla(x["k"]),
        _to_fla(x["v"]),
        _to_fla(x["decay_channel"]),
        scale=1.0,
        output_final_state=True,
    )
    return ours, (_from_fla(o), state)


def _delta_rule(x: dict[str, Tensor]) -> tuple[Result, Result]:
    from fla.ops.delta_rule import chunk_delta_rule

    ours = delta_rule_chunked(x["q"], x["k"], x["v"], x["beta"])
    o, state = chunk_delta_rule(
        _to_fla(x["q"]),
        _to_fla(x["k"]),
        _to_fla(x["v"]),
        _to_fla(x["beta"]),
        scale=1.0,
        output_final_state=True,
    )
    return ours, (_from_fla(o), state)


def _gated_delta_rule(x: dict[str, Tensor]) -> tuple[Result, Result]:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    ours = delta_rule_chunked(x["q"], x["k"], x["v"], x["beta"], log_decay=x["decay_scalar"])
    o, state = chunk_gated_delta_rule(
        _to_fla(x["q"]),
        _to_fla(x["k"]),
        _to_fla(x["v"]),
        _to_fla(x["decay_scalar"]),
        _to_fla(x["beta"]),
        scale=1.0,
        output_final_state=True,
    )
    return ours, (_from_fla(o), state)


def _kda(x: dict[str, Tensor]) -> tuple[Result, Result]:
    from fla.ops.kda import chunk_kda

    ours = delta_rule_chunked(x["q"], x["k"], x["v"], x["beta"], log_decay=x["decay_channel"])
    o, state = chunk_kda(
        _to_fla(x["q"]),
        _to_fla(x["k"]),
        _to_fla(x["v"]),
        _to_fla(x["decay_channel"]),
        _to_fla(x["beta"]),
        scale=1.0,
        output_final_state=True,
    )
    return ours, (_from_fla(o), state)


# name -> (runner, keys must be unit-norm)
KERNELS: dict[str, tuple[Callable[[dict[str, Tensor]], tuple[Result, Result]], bool]] = {
    "linear_attn": (_linear_attn, False),
    "gla": (_gla, False),
    "delta_rule": (_delta_rule, True),
    "gated_delta_rule": (_gated_delta_rule, True),
    "kda": (_kda, True),
}

# fla's chunk_delta_rule asserts q.dtype != float32, so that pair is not comparable.
CASES = [
    (name, dtype)
    for name in KERNELS
    for dtype in (torch.float32, torch.bfloat16)
    if (name, dtype) != ("delta_rule", torch.float32)
]


@pytest.mark.parametrize(("kernel", "dtype"), CASES, ids=[f"{n}-{d}" for n, d in CASES])
def test_chunked_matches_fla(kernel: str, dtype: torch.dtype):
    """Our chunked kernel and the ``fla`` kernel agree on outputs and final state."""
    run, unit_norm = KERNELS[kernel]
    atol, rtol = TOLERANCE[dtype]
    with torch.no_grad():
        (o_ours, s_ours), (o_fla, s_fla) = run(_inputs(dtype, unit_norm=unit_norm))

    assert o_ours.shape == o_fla.shape == (B, H, T, D)
    assert s_ours.shape == s_fla.shape == (B, H, D, D)
    torch.testing.assert_close(o_ours.float(), o_fla.float(), atol=atol, rtol=rtol)
    torch.testing.assert_close(s_ours.float(), s_fla.float(), atol=atol, rtol=rtol)
