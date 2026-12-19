"""Device and precision selection.

Training runs in float32 on the CPU and under bfloat16 autocast on accelerators. Autocast keeps
the weights and optimiser state in float32 and runs the matrix multiplications in bfloat16;
bfloat16 has the exponent range of float32, so no loss scaling is needed (float16 would need
it, which this harness does not implement).
"""

from __future__ import annotations

import torch


def resolve_device(name: str) -> torch.device:
    """Turn a config device name into a ``torch.device``.

    ``"auto"`` picks CUDA, then Apple's MPS, then the CPU. An explicit ``cuda`` or ``mps``
    that is not available raises ``ValueError`` rather than failing later inside PyTorch.
    """
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("device 'cuda' requested but CUDA is not available")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("device 'mps' requested but MPS is not available")
    return device


def resolve_precision(name: str, device: torch.device) -> torch.dtype | None:
    """The autocast dtype for ``name`` on ``device``; ``None`` means plain float32.

    ``"auto"`` is bfloat16 on CUDA when the GPU supports it and on MPS, float32 elsewhere
    (a CPU run stays float32 unless ``"bf16"`` is asked for explicitly). ``"fp32"`` is always
    float32 and ``"bf16"`` always bfloat16.
    """
    if name == "fp32":
        return None
    if name == "bf16":
        return torch.bfloat16
    if name == "auto":
        if device.type == "cuda" and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        if device.type == "mps":
            return torch.bfloat16
        return None
    raise ValueError(f"unknown precision {name!r}: use 'auto', 'fp32' or 'bf16' (not fp16)")
