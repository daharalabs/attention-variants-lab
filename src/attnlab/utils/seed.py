"""Seeding helper for reproducible experiments."""

from __future__ import annotations

import operator
import os
import random
from typing import SupportsIndex

import numpy as np
import torch

#: NumPy's legacy ``seed`` accepts values in ``[0, 2**32 - 1]``.
MAX_SEED = 2**32 - 1


def set_seed(seed: SupportsIndex, *, deterministic: bool = False) -> None:
    """Seed Python, NumPy and PyTorch (CPU and all CUDA devices).

    Call this once, first thing in a run: before building models, creating tensors, starting
    DataLoader workers or doing any CUDA work. Randomness consumed earlier is not rewound, and
    ``deterministic=True`` sets ``CUBLAS_WORKSPACE_CONFIG``, which cuBLAS only reads before its
    first use in the process.

    Args:
        seed: Integer in ``[0, 2**32 - 1]``. Any integer-like value that implements
            ``__index__`` is accepted (for example ``numpy.int64``); ``bool`` is rejected.
        deterministic: If true, also ask PyTorch for deterministic kernels. This can be
            slower and makes operations without a deterministic implementation emit a
            warning instead of silently varying between runs.

    Raises:
        TypeError: If ``seed`` is not an integer (``bool`` and floats are rejected).
        ValueError: If ``seed`` is outside ``[0, 2**32 - 1]``.
    """
    if isinstance(seed, bool):
        raise TypeError("seed must be an int, got bool")
    try:
        seed = operator.index(seed)  # also accepts numpy integers; rejects floats and strings
    except TypeError:
        raise TypeError(f"seed must be an int, got {type(seed).__name__}") from None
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
