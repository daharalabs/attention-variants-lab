"""The contract every registered token mixer must satisfy.

Each test takes ``mixer_name`` and is parametrised by ``tests/conftest.py`` over every mixer
in the registry, so a mechanism added later is checked for shapes, causality, decode
equivalence, cache size, bf16 and gradients without any new test code. A mixer opts in by
adding its entry to ``MIXER_TEST_KWARGS`` in ``tests/_kwargs.py``.

Decode-versus-full tolerance (float32): ``atol=1e-5, rtol=1e-4``.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch
from torch import nn

from _kwargs import MIXER_TEST_KWARGS
from attnlab.attention.base import Mixer, MixerConfig
from attnlab.attention.registry import build_mixer, mixer_class
from attnlab.positional.base import PositionalScheme

pytestmark = pytest.mark.unit

MakeMixer = Callable[..., Mixer]
T = 13
B = 2


def _assert_decode_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    """Decode-versus-full tolerance in float32."""
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)


def _inputs(t: int = T, batch: int = B, seed: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(batch, t, 32, generator=gen), torch.arange(t)


def _empty_cache(mixer: Mixer, batch: int = B):
    return mixer.init_cache(batch, torch.device("cpu"), torch.float32)


def _prefill_then_decode(mixer: Mixer, x: torch.Tensor, n_prefill: int) -> torch.Tensor:
    """Run ``x[:, :n_prefill]`` as one chunk, then the rest one token at a time."""
    cache = _empty_cache(mixer, x.shape[0])
    outputs = []
    if n_prefill:
        y, cache = mixer(x[:, :n_prefill], torch.arange(n_prefill), cache)
        outputs.append(y)
    for t in range(n_prefill, x.shape[1]):
        y, cache = mixer(x[:, t : t + 1], torch.tensor([t]), cache)
        outputs.append(y)
    return torch.cat(outputs, dim=1)


def test_shapes_and_dtype(make_mixer: MakeMixer, mixer_name: str):
    x, positions = _inputs()
    y, cache = make_mixer(mixer_name)(x, positions)
    assert y.shape == x.shape and y.dtype == x.dtype
    assert cache is None


def test_causality(make_mixer: MakeMixer, mixer_name: str):
    mixer = make_mixer(mixer_name)
    x, positions = _inputs()
    perturbed = x.clone()
    perturbed[:, 7:] += torch.randn_like(perturbed[:, 7:])
    with torch.no_grad():
        y, _ = mixer(x, positions)
        y2, _ = mixer(perturbed, positions)
    torch.testing.assert_close(y2[:, :7], y[:, :7], atol=1e-6, rtol=0)


def test_full_forward_matches_stepwise_decode(make_mixer: MakeMixer, mixer_name: str):
    mixer = make_mixer(mixer_name)
    x, positions = _inputs()
    with torch.no_grad():
        full, _ = mixer(x, positions)
        stepwise = _prefill_then_decode(mixer, x, 0)
    _assert_decode_close(stepwise, full)


def test_prefill_then_decode_matches_full(make_mixer: MakeMixer, mixer_name: str):
    # Prefill 5 tokens, then decode 8 single steps: with a window of 4 the ring wraps, and with
    # chunked or blocked mixers the prefill length is not a multiple of the chunk.
    mixer = make_mixer(mixer_name)
    x, positions = _inputs()
    with torch.no_grad():
        full, _ = mixer(x, positions)
        mixed = _prefill_then_decode(mixer, x, 5)
    _assert_decode_close(mixed, full)


def test_decode_first_token_from_empty_cache(make_mixer: MakeMixer, mixer_name: str):
    mixer = make_mixer(mixer_name)
    x, _ = _inputs(t=1)
    with torch.no_grad():
        full, _ = mixer(x, torch.arange(1))
        cached, _ = mixer(x, torch.arange(1), _empty_cache(mixer))
    _assert_decode_close(cached, full)


def test_measured_cache_bytes_match_formula(make_mixer: MakeMixer, mixer_name: str):
    mixer = make_mixer(mixer_name)
    x, _ = _inputs()
    cache = _empty_cache(mixer)
    with torch.no_grad():
        _, cache = mixer(x[:, :5], torch.arange(5), cache)
        for t in range(5, T):
            _, cache = mixer(x[:, t : t + 1], torch.tensor([t]), cache)
    assert cache is not None
    assert cache.nbytes() == mixer.cache_bytes(T, torch.float32, batch=B)


def test_bf16_forward_finite(make_mixer: MakeMixer, mixer_name: str):
    mixer = make_mixer(mixer_name).to(torch.bfloat16)
    x, positions = _inputs()
    with torch.no_grad():
        y, _ = mixer(x.to(torch.bfloat16), positions)
    assert y.dtype == torch.bfloat16 and bool(torch.isfinite(y).all())


def test_gradients_reach_every_parameter(make_mixer: MakeMixer, mixer_name: str):
    mixer = make_mixer(mixer_name)
    x, positions = _inputs()
    y, _ = mixer(x, positions)
    loss = y.sum()
    if mixer.aux_loss is not None:  # parameters used only by an auxiliary loss (indexers)
        loss = loss + mixer.aux_loss
    loss.backward()
    for name, p in mixer.named_parameters():
        assert p.grad is not None, f"{mixer_name}.{name} received no gradient"
        assert bool(torch.isfinite(p.grad).all()), f"{mixer_name}.{name} gradient not finite"


def test_output_projection_is_a_linear_named_w_o(make_mixer: MakeMixer, mixer_name: str):
    # The model scales W_o at init (residual-branch scaling), so every mixer must expose it.
    assert isinstance(make_mixer(mixer_name).W_o, nn.Linear)


def test_aux_loss_is_reset_every_forward(make_mixer: MakeMixer, mixer_name: str):
    # A stale auxiliary loss from the previous step must never leak into the next one.
    mixer = make_mixer(mixer_name)
    x, positions = _inputs()
    sentinel = torch.tensor(123.0)
    mixer.aux_loss = sentinel
    with torch.no_grad():
        mixer(x, positions)
    assert mixer.aux_loss is not sentinel


def _stub_scheme(kind: str) -> PositionalScheme:
    class Stub(PositionalScheme):
        name = f"stub-{kind}"

    Stub.kind = kind  # type: ignore[assignment]
    return Stub(d_model=32, n_heads=4, head_dim=8, max_seq_len=64)


def test_rejects_unsupported_positional_kinds(tiny_mixer_cfg: MixerConfig, mixer_name: str):
    accepted = mixer_class(mixer_name).accepts | {"none", "additive"}
    unsupported = [kind for kind in ("rotary", "bias") if kind not in accepted]
    if not unsupported:
        pytest.skip("accepts every kind")
    for kind in unsupported:
        with pytest.raises(ValueError, match=f"stub-{kind}"):
            build_mixer(
                mixer_name,
                tiny_mixer_cfg,
                _stub_scheme(kind),
                0,
                **MIXER_TEST_KWARGS[mixer_name],
            )


def test_every_mixer_has_test_kwargs(mixer_name: str):
    assert mixer_name in MIXER_TEST_KWARGS, (
        f"add MIXER_TEST_KWARGS[{mixer_name!r}] in tests/_kwargs.py"
    )
