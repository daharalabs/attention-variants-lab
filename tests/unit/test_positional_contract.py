"""The contract every registered positional scheme must satisfy.

Each test takes ``positional_name`` and is parametrised by ``tests/conftest.py`` over every
scheme in the registry. The tests build a two-layer ``DecoderLM`` rather than a bare mixer:
an additive scheme is applied by the model, so a mixer-only test would never exercise it. A
scheme opts in by adding its entry to ``POSITIONAL_TEST_KWARGS`` in ``tests/_kwargs.py``.

Decode-versus-full tolerance (float32): ``atol=1e-5``.
"""

from __future__ import annotations

import pytest
import torch

from _kwargs import POSITIONAL_TEST_KWARGS
from attnlab.models.config import ModelConfig
from attnlab.models.decoder import DecoderLM
from attnlab.positional.registry import build_positional

pytestmark = pytest.mark.unit

T = 13
B = 2
VOCAB = 64


def _model(positional_name: str) -> DecoderLM:
    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=VOCAB,
        d_model=32,
        n_layers=2,
        n_heads=4,
        head_dim=8,
        max_seq_len=64,
        mixer="mha",
        positional=positional_name,
        positional_kwargs=dict(POSITIONAL_TEST_KWARGS[positional_name]),
    )
    return DecoderLM(cfg).eval()


def _tokens(t: int = T) -> torch.Tensor:
    gen = torch.Generator().manual_seed(1)
    return torch.randint(0, VOCAB, (B, t), generator=gen)


def test_logits_shape_and_finite(positional_name: str):
    with torch.no_grad():
        logits = _model(positional_name)(_tokens()).logits
    assert logits.shape == (B, T, VOCAB) and bool(torch.isfinite(logits).all())


def test_causality(positional_name: str):
    model = _model(positional_name)
    idx = _tokens()
    perturbed = idx.clone()
    perturbed[:, 7:] = (perturbed[:, 7:] + 1) % VOCAB
    with torch.no_grad():
        logits = model(idx).logits
        logits2 = model(perturbed).logits
    torch.testing.assert_close(logits2[:, :7], logits[:, :7], atol=1e-6, rtol=0)
    assert not torch.allclose(logits2[:, 7:], logits[:, 7:])  # the perturbation is visible later


def test_decode_matches_full(positional_name: str):
    model = _model(positional_name)
    scheme = build_positional(
        positional_name,
        d_model=32,
        n_heads=4,
        head_dim=8,
        max_seq_len=64,
        **POSITIONAL_TEST_KWARGS[positional_name],
    )
    if not type(scheme).exact_cached_decode:
        pytest.skip(f"{positional_name} cached decode differs from the full forward by design")
    idx = _tokens()
    with torch.no_grad():
        full = model(idx).logits
        caches = model.init_caches(B, idx.device, torch.float32)
        steps = [model(idx[:, t : t + 1], caches=caches).logits for t in range(T)]
    torch.testing.assert_close(torch.cat(steps, dim=1), full, atol=1e-5, rtol=0)


def test_bf16_forward_finite(positional_name: str):
    model = _model(positional_name).to(torch.bfloat16)
    with torch.no_grad():
        logits = model(_tokens()).logits
    assert logits.dtype == torch.bfloat16 and bool(torch.isfinite(logits).all())


def test_every_positional_has_test_kwargs(positional_name: str):
    assert positional_name in POSITIONAL_TEST_KWARGS, (
        f"add POSITIONAL_TEST_KWARGS[{positional_name!r}] in tests/_kwargs.py"
    )
