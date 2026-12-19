"""The mixer x positional matrix: every accepted pair builds, is causal and decodes.

``test_mixer_contract.py`` runs each mixer with one positional scheme and
``test_positional_contract.py`` runs each scheme with one mixer, so a pairing that neither
file exercises (``sliding_window`` with ``alibi``, ``dsa`` with ``rope_yarn``) could break
unnoticed. This file closes the gap by building a tiny ``DecoderLM`` for every pair the
registries accept.

A pair is accepted when the scheme's ``kind`` is one the mixer takes (``Mixer.accepts``) or
one every mixer takes (``"none"``, ``"additive"``). The pairs are derived from the registries
at import time, so a mechanism or a scheme added later joins the matrix without new test code.

Tolerances (float32): causality ``atol=1e-6``; cached decode against the full forward
``atol=1e-5, rtol=1e-4``.
"""

from __future__ import annotations

import pytest
import torch

import attnlab.attention
import attnlab.positional  # noqa: F401  (imports every scheme module, which registers it)
from _kwargs import MIXER_TEST_KWARGS, POSITIONAL_TEST_KWARGS
from attnlab.attention.registry import mixer_class, mixer_names
from attnlab.models.config import ModelConfig
from attnlab.models.decoder import DecoderLM
from attnlab.positional.base import PositionalScheme
from attnlab.positional.registry import build_positional, positional_names

pytestmark = pytest.mark.unit

T = 13
B = 2
VOCAB = 64
N_PREFILL = 5

# Pairs the registries accept but whose build is refused by a documented guard at the test
# sizes. The test asserts the guard instead of skipping the pair.
KNOWN_GUARDS: dict[tuple[str, str], str] = {
    # csa rotates a compressed-key slice only (width 2 here), too narrow for NTK scaling.
    ("csa", "rope_ntk"): "rotary width of at least 4",
}


def _scheme_class(positional: str) -> type[PositionalScheme]:
    """The class registered as ``positional``, from a tiny build with its test kwargs."""
    return type(
        build_positional(
            positional,
            d_model=32,
            n_heads=4,
            head_dim=8,
            max_seq_len=64,
            **POSITIONAL_TEST_KWARGS[positional],
        )
    )


def _accepted_pairs() -> list[tuple[str, str]]:
    kinds = {name: _scheme_class(name).kind for name in positional_names()}
    return [
        (mixer, positional)
        for mixer in mixer_names()
        for positional in positional_names()
        if kinds[positional] in mixer_class(mixer).accepts | {"none", "additive"}
    ]


PAIRS: list[tuple[str, str]] = _accepted_pairs()


def _model(mixer: str, positional: str) -> DecoderLM:
    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=VOCAB,
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        head_dim=8,
        max_seq_len=64,
        mixer=mixer,
        mixer_kwargs=dict(MIXER_TEST_KWARGS[mixer]),
        positional=positional,
        positional_kwargs=dict(POSITIONAL_TEST_KWARGS[positional]),
    )
    return DecoderLM(cfg).eval()


def _tokens() -> torch.Tensor:
    gen = torch.Generator().manual_seed(1)
    return torch.randint(0, VOCAB, (B, T), generator=gen)


@pytest.mark.parametrize(("mixer", "positional"), PAIRS, ids=[f"{m}-{p}" for m, p in PAIRS])
def test_pair_is_causal_and_decodes_like_the_full_forward(mixer: str, positional: str):
    model = _model(mixer, positional)
    idx = _tokens()

    if (mixer, positional) in KNOWN_GUARDS:
        with pytest.raises(ValueError, match=KNOWN_GUARDS[(mixer, positional)]):
            model(idx)
        return

    perturbed = idx.clone()
    perturbed[:, 7:] = (perturbed[:, 7:] + 1) % VOCAB
    with torch.no_grad():
        full = model(idx).logits
        full_perturbed = model(perturbed).logits
    assert bool(torch.isfinite(full).all())
    torch.testing.assert_close(full_perturbed[:, :7], full[:, :7], atol=1e-6, rtol=0)

    if not _scheme_class(positional).exact_cached_decode:
        return  # cached decode differs from the full forward by design for this scheme
    with torch.no_grad():
        caches = model.init_caches(B, idx.device, torch.float32)
        outputs = [model(idx[:, :N_PREFILL], caches=caches).logits]
        outputs += [model(idx[:, t : t + 1], caches=caches).logits for t in range(N_PREFILL, T)]
    torch.testing.assert_close(torch.cat(outputs, dim=1), full, atol=1e-5, rtol=1e-4)


def test_known_guards_are_still_accepted_pairs():
    stale = [pair for pair in KNOWN_GUARDS if pair not in PAIRS]
    assert not stale, f"KNOWN_GUARDS entries that are no longer accepted pairs: {stale}"


def test_the_matrix_is_not_empty():
    assert len(PAIRS) > len(mixer_names())  # more than one scheme per mixer
