"""Restricted-read mixers with the score-bias positional schemes (ALiBi, T5, Shaw).

The shared contract suite pairs every mixer with RoPE or NoPE only, so this file runs the six
restricted-read mixers with each real bias scheme: a cached step-by-step decode must equal the
full forward pass, whatever order the tokens arrive in. StreamingSink's re-indexed mode is
checked against plain attention over the compacted key list.
"""

from __future__ import annotations

import pytest
import torch

import attnlab.attention  # noqa: F401  (registers the mixers)
from _kwargs import MIXER_TEST_KWARGS, POSITIONAL_TEST_KWARGS
from attnlab.attention.base import Mixer, MixerConfig
from attnlab.attention.registry import build_mixer
from attnlab.attention.streaming_sink import StreamingSink
from attnlab.positional.registry import build_positional

pytestmark = pytest.mark.unit

RESTRICTED_MIXERS = [
    "sliding_window",
    "sliding_window_sink",
    "streaming_sink",
    "sparse_strided",
    "sparse_fixed",
    "topk",
]
T = 13
# Single steps; a short prefill then single steps; two prefill chunks.
SCHEDULES = ([1] * T, [5] + [1] * 8, [7, 6])
CFG = MixerConfig(d_model=32, n_heads=4, n_kv_heads=2, head_dim=8, n_layers=2, max_seq_len=64)


def _positional(scheme: str):
    pos = build_positional(
        scheme,
        d_model=CFG.d_model,
        n_heads=CFG.n_heads,
        head_dim=CFG.head_dim,
        max_seq_len=CFG.max_seq_len,
        **POSITIONAL_TEST_KWARGS[scheme],
    ).double()
    with torch.no_grad():
        for parameter in pos.parameters():  # T5's table starts at zero, which would test nothing
            parameter.normal_(0.0, 0.5)
    return pos


def _run(mixer: Mixer, x: torch.Tensor, schedule: list[int]) -> torch.Tensor:
    cache = mixer.init_cache(x.shape[0], torch.device("cpu"), x.dtype)
    outputs, start = [], 0
    for n in schedule:
        y, cache = mixer(x[:, start : start + n], torch.arange(start, start + n), cache)
        outputs.append(y)
        start += n
    return torch.cat(outputs, dim=1)


@pytest.mark.parametrize("scheme", ["alibi", "t5", "shaw"])
@pytest.mark.parametrize("name", RESTRICTED_MIXERS)
def test_cached_decode_equals_full_forward_with_bias_scheme(name: str, scheme: str):
    torch.manual_seed(0)
    mixer = build_mixer(name, CFG, _positional(scheme), 0, **MIXER_TEST_KWARGS[name])
    mixer = mixer.double().eval()
    x = torch.randn(2, T, CFG.d_model, dtype=torch.float64)
    with torch.no_grad():
        full, _ = mixer(x, torch.arange(T))
        for schedule in SCHEDULES:
            torch.testing.assert_close(_run(mixer, x, schedule), full, atol=1e-10, rtol=0)


@pytest.mark.parametrize("scheme", ["rope", "alibi", "t5", "shaw"])
def test_streaming_sink_reindexed_step_equals_gqa_over_the_compacted_keys(scheme: str):
    """With ``reindex_positions=True`` a decode step is ordinary attention over the kept
    tokens (sinks plus window) numbered 0, 1, 2, ... in the cache, so ``gqa`` run on just
    those tokens, last token as the query, must give the same output."""
    n_sink, window = 2, 4
    torch.manual_seed(0)
    pos = _positional(scheme)
    sink = build_mixer(
        "streaming_sink", CFG, pos, 0, n_sink=n_sink, window=window, reindex_positions=True
    ).double()
    ref = build_mixer("gqa", CFG, pos, 0).double()
    ref.load_state_dict(sink.state_dict())
    assert isinstance(sink, StreamingSink)
    x = torch.randn(1, T, CFG.d_model, dtype=torch.float64)
    cache = sink.init_cache(1, torch.device("cpu"), x.dtype)
    with torch.no_grad():
        for t in range(T):
            y, cache = sink(x[:, t : t + 1], torch.tensor([t]), cache)
            kept = [j for j in range(t + 1) if j < n_sink or t - j < window]
            expected, _ = ref(x[:, kept], torch.arange(len(kept)))
            torch.testing.assert_close(y[:, 0], expected[:, -1], atol=1e-10, rtol=0)
