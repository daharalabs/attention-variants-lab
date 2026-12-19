"""Seeding helper for reproducible experiments."""

from __future__ import annotations

import os
import random

import numpy as np
import torch

#: NumPy's legacy ``seed`` accepts values in ``[0, 2**32 - 1]``.
MAX_SEED = 2**32 - 1


def set_seed(seed: int, *, deterministic: bool = False) -> None:
    """Seed Python, NumPy and PyTorch (CPU and all CUDA devices).

    Args:
        seed: Non-negative integer no larger than ``2**32 - 1``.
        deterministic: If true, also ask PyTorch for deterministic kernels. This can be
            slower and makes operations without a deterministic implementation emit a
            warning instead of silently varying between runs.

    Raises:
        TypeError: If ``seed`` is not an ``int`` (``bool`` is rejected too).
        ValueError: If ``seed`` is outside ``[0, 2**32 - 1]``.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"seed must be an int, got {type(seed).__name__}")
    if not 0 <= seed <= MAX_SEED:
        raise ValueError(f"seed must be in [0, {MAX_SEED}], got {seed}")

    # Only affects subprocesses started after this call (hash randomisation is fixed at
    # interpreter start), but it keeps child processes consistent with the parent.
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - legacy global seed on purpose: library code may use it
    torch.manual_seed(seed)  # also seeds every CUDA device

    if deterministic:
        # Required by cuBLAS for deterministic matmuls on CUDA >= 10.2.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
