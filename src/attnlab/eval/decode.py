"""Decode-time measurements: how big the cache really is and how fast cached decoding runs.

:func:`measured_cache_bytes` counts the bytes the caches hold after a real prefill, to be
compared with each mixer's analytical ``cache_bytes``. :func:`decode_throughput` times
one-token-at-a-time generation, the regime where the cache decides the speed: every step
reads the whole cache from memory.
"""

from __future__ import annotations

import time

import torch
from torch import Tensor

from attnlab.eval.metrics import evaluating
from attnlab.models.decoder import DecoderLM


def _synchronize(device: torch.device) -> None:
    """Wait for queued device work, so a wall-clock reading covers it (no-op on CPU)."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _random_tokens(model: DecoderLM, batch: int, length: int, device: torch.device) -> Tensor:
    """Seeded random token ids ``[batch, length]`` (drawn on CPU so the stream is portable)."""
    gen = torch.Generator().manual_seed(0)
    ids = torch.randint(0, model.cfg.vocab_size, (batch, length), generator=gen)
    return ids.to(device)


def measured_cache_bytes(
    model: DecoderLM, context_len: int, *, dtype: torch.dtype, batch: int = 1
) -> int:
    """Bytes held by the model's caches after prefilling ``context_len`` random tokens.

    ``dtype`` is the cache dtype and should match the model's parameter dtype (a cache cannot
    be concatenated with entries of another dtype). The count is the sum of
    :meth:`~attnlab.attention.cache.Cache.nbytes` over the layers, so it is the figure to
    compare with ``model.cache_bytes(context_len, dtype, batch)``.
    """
    device = next(model.parameters()).device
    with evaluating(model):
        caches = model.init_caches(batch, device, dtype)
        model(_random_tokens(model, batch, context_len, device), caches=caches)
    return sum(c.nbytes() for c in caches)


def decode_throughput(
    model: DecoderLM,
    *,
    prompt_len: int,
    new_tokens: int,
    batch: int,
    device: torch.device,
    warmup: int = 2,
) -> float:
    """Tokens per second of cached single-token greedy decoding after a prefill.

    Prefills a random prompt of ``prompt_len`` tokens, runs ``warmup`` untimed decode steps
    (kernel launch and allocator warm-up), then times ``new_tokens`` steps. Throughput counts
    every sequence of the batch: ``batch * new_tokens / seconds``. The device is synchronised
    before the clock starts and again before it stops, so asynchronous GPU work is included.
    The model must already live on ``device``.
    """
    if new_tokens < 1:
        raise ValueError(f"new_tokens must be at least 1, got {new_tokens}")
    dtype = next(model.parameters()).dtype
    with evaluating(model):
        caches = model.init_caches(batch, device, dtype)
        out = model(_random_tokens(model, batch, prompt_len, device), caches=caches)
        nxt = out.logits[:, -1].argmax(dim=-1, keepdim=True)
        for _ in range(warmup):
            nxt = model(nxt, caches=caches).logits[:, -1].argmax(dim=-1, keepdim=True)
        _synchronize(device)
        start = time.perf_counter()
        for _ in range(new_tokens):
            nxt = model(nxt, caches=caches).logits[:, -1].argmax(dim=-1, keepdim=True)
        _synchronize(device)
        elapsed = time.perf_counter() - start
    return batch * new_tokens / elapsed
