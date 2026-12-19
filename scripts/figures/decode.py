"""One-token-at-a-time decoding traces from the real mixers, for the per-family GIFs.

Each function runs the actual mixer with its actual cache on a seeded input and records what
the cache holds after every token: tensor shapes, the measured size (``Cache.nbytes``) and the
analytical size (``Mixer.cache_bytes``). The two are asserted equal, as the mixer contract
requires, so every number printed in a figure is the number the code produces.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from attnlab.attention._recurrent import delta_rule_recurrent, gated_linear_recurrent
from attnlab.attention.base import MixerConfig
from attnlab.attention.cache import CompositeCache, KVCache, LatentCache, RingKVCache
from attnlab.attention.deltanet import DeltaNet
from attnlab.attention.mha import MHA
from attnlab.attention.mla import MLA
from attnlab.attention.sliding_window import SlidingWindow
from attnlab.attention.streaming_sink import StreamingSink

from .patterns import make_mha, make_mixer, seeded_input

#: The 30M base model of the lab (``configs/base_30m.yaml``) with GQA's two KV heads.
BASE = MixerConfig(d_model=384, n_heads=6, n_kv_heads=2, head_dim=64, n_layers=6, max_seq_len=1024)
DTYPE = torch.bfloat16
ELSIZE = 2  # bytes of bfloat16


@dataclass
class KVStep:
    """Cache state of a softmax mixer after ``length`` tokens."""

    length: int
    k_shape: tuple[int, ...]
    nbytes: int


def decode_kv(name: str, steps: int) -> list[KVStep]:
    """Decode ``steps`` tokens through ``mha``, ``gqa`` or ``mqa`` with the base-model shapes."""
    mixer = make_mixer(name, cfg=BASE, positional="rope").to(DTYPE)
    cache = mixer.init_cache(1, torch.device("cpu"), DTYPE)
    x = seeded_input(steps, BASE).to(DTYPE)
    out: list[KVStep] = []
    with torch.no_grad():
        for t in range(steps):
            mixer(x[:, t : t + 1], torch.tensor([t]), cache)
            assert isinstance(cache, KVCache) and cache.k is not None
            assert cache.nbytes() == mixer.cache_bytes(t + 1, DTYPE), name
            out.append(KVStep(t + 1, tuple(cache.k.shape), cache.nbytes()))
    return out


@dataclass
class LatentStep:
    length: int
    c_shape: tuple[int, ...]
    r_shape: tuple[int, ...]
    nbytes: int


def decode_mla(steps: int) -> tuple[list[LatentStep], int, int]:
    """Decode through ``mla``; also returns ``(d_c, d_R)`` of the mixer."""
    mixer = make_mixer("mla", cfg=BASE, positional="rope").to(DTYPE)
    assert isinstance(mixer, MLA)
    cache = mixer.init_cache(1, torch.device("cpu"), DTYPE)
    x = seeded_input(steps, BASE).to(DTYPE)
    out: list[LatentStep] = []
    with torch.no_grad():
        for t in range(steps):
            mixer(x[:, t : t + 1], torch.tensor([t]), cache)
            assert isinstance(cache, LatentCache)
            assert cache.c_kv is not None and cache.k_rope is not None
            assert cache.nbytes() == mixer.cache_bytes(t + 1, DTYPE)
            out.append(
                LatentStep(
                    t + 1, tuple(cache.c_kv.shape), tuple(cache.k_rope.shape), cache.nbytes()
                )
            )
    return out, mixer.kv_latent_dim, mixer.rope_dim


def bytes_per_token(name: str, context_len: int = 1) -> int:
    """``cache_bytes`` of the mixer ``name`` (base-model shapes, bfloat16) at ``context_len``."""
    return make_mixer(name, cfg=BASE, positional="rope").cache_bytes(context_len, DTYPE)


@dataclass
class RingStep:
    """Slot contents after ``length`` tokens; token ``p`` is stored as the value ``p + 1``."""

    length: int
    sink: list[int]  # token ids (0-based) held in the pinned sink slots, in slot order
    ring: list[int]  # token ids held in each ring slot, slot 0 first; -1 = still empty
    nbytes: int
    analytic: int


def _slots(cache: RingKVCache, window: int) -> list[int]:
    held = [-1] * window
    if cache.k is not None:
        values = cache.k[0, 0, :, 0].float().round().long().tolist()
        for slot, v in enumerate(values):
            held[slot] = int(v) - 1
    return held


def decode_ring(steps: int, window: int, n_sink: int = 0) -> list[RingStep]:
    """Decode through ``sliding_window`` (``n_sink = 0``) or ``streaming_sink``.

    Keys are filled with the token's index plus one so the slot contents can be read back from
    the real cache: this shows where the ring buffer puts every token, wraparound included.
    """
    h, d = BASE.n_kv_heads, BASE.head_dim
    mixer: MHA
    if n_sink:
        mixer = make_mha("streaming_sink", cfg=BASE, n_sink=n_sink, window=window)
        assert isinstance(mixer, StreamingSink)
    else:
        mixer = make_mha("sliding_window", cfg=BASE, window=window)
        assert isinstance(mixer, SlidingWindow)
    cache = mixer.init_cache(1, torch.device("cpu"), DTYPE)
    out: list[RingStep] = []
    for t in range(steps):
        k = torch.full((1, h, 1, d), float(t + 1), dtype=DTYPE)
        positions = torch.tensor([t])
        mixer._cache_step(k, k.clone(), positions, cache)
        if n_sink:
            assert isinstance(cache, CompositeCache)
            sink_cache, ring_cache = cache.parts["sink"], cache.parts["recent"]
            assert isinstance(sink_cache, KVCache) and isinstance(ring_cache, RingKVCache)
            sink = (
                []
                if sink_cache.k is None
                else [int(v) - 1 for v in sink_cache.k[0, 0, :, 0].float().round().long().tolist()]
            )
            ring = _slots(ring_cache, window)
        else:
            assert isinstance(cache, RingKVCache)
            sink, ring = [], _slots(cache, window)
        out.append(RingStep(t + 1, sink, ring, cache.nbytes(), mixer.cache_bytes(t + 1, DTYPE)))
        assert out[-1].nbytes == out[-1].analytic
    return out


@dataclass
class StateTrace:
    """The ``d_k x d_v`` state of additive linear attention and of the delta rule, step by step.

    The sequence is the repo's own delta-rule test (``test_delta_rule_corrects_overwritten_
    association``) with two more value channels: key A is written with v=40, then (after an
    unrelated key B) rewritten with v=55; reading key A gives 95 when additive and 55 under the
    delta rule.
    """

    labels: list[str]  # what arrived at each step
    keys: list[str]  # "A", "B" or "?" (the query)
    values: list[list[float]]
    additive: list[torch.Tensor]  # state after each step, [d_k, d_v]
    delta: list[torch.Tensor]
    additive_read: torch.Tensor  # output of reading key A at the last step
    delta_read: torch.Tensor
    delta_predict: torch.Tensor  # what the delta state predicts for key A just before step 3
    d_k: int = 4
    d_v: int = 3
    extra: dict[str, float] = field(default_factory=dict)


def state_trace() -> StateTrace:
    f64 = torch.float64
    d_k, d_v = 4, 3
    e = torch.eye(d_k, dtype=f64)
    A, B = e[0], e[1]
    # Channel 0 is the test's 40 then 55; channels 1 and 2 are extra, so S is a matrix.
    v_rows = [[40.0, 7.0, 0.0], [0.0, 20.0, 33.0], [55.0, 0.0, 12.0], [0.0, 0.0, 0.0]]
    k = torch.stack([A, B, A, torch.zeros(d_k, dtype=f64)])[None, None]
    v = torch.tensor(v_rows, dtype=f64)[None, None]
    q = torch.stack([torch.zeros(d_k, dtype=f64)] * 3 + [A])[None, None]
    beta = torch.tensor([[[1.0, 1.0, 1.0, 0.0]]], dtype=f64)
    add_states, delta_states = [], []
    for n in range(0, 5):  # prefix lengths; the 4th "token" is the query (no write: k = 0)
        if n == 0:
            add_states.append(torch.zeros(d_k, d_v, dtype=f64))
            delta_states.append(torch.zeros(d_k, d_v, dtype=f64))
            continue
        _, sa = gated_linear_recurrent(q[:, :, :n], k[:, :, :n], v[:, :, :n])
        _, sd = delta_rule_recurrent(q[:, :, :n], k[:, :, :n], v[:, :, :n], beta[:, :, :n])
        add_states.append(sa[0, 0])
        delta_states.append(sd[0, 0])
    oa, _ = gated_linear_recurrent(q, k, v)
    od, _ = delta_rule_recurrent(q, k, v, beta)
    assert torch.allclose(oa[0, 0, 3], add_states[4].T @ A)
    return StateTrace(
        labels=[
            "start",
            "token 1: key A, value 40",
            "token 2: key B",
            "token 3: key A again, value 55",
            "query: read key A",
        ],
        keys=["", "A", "B", "A", "A"],
        values=v_rows,
        additive=add_states,
        delta=delta_states,
        additive_read=oa[0, 0, 3],
        delta_read=od[0, 0, 3],
        delta_predict=delta_states[2].T @ A,
    )


def state_bytes() -> tuple[int, int, int]:
    """``(state bytes at 1 token, at 131072 tokens, d_k * d_v)`` of the ``deltanet`` mixer."""
    mixer = make_mixer("deltanet", cfg=BASE, positional="nope", chunk_size=4, conv_size=4)
    assert isinstance(mixer, DeltaNet)
    return mixer.cache_bytes(1, DTYPE), mixer.cache_bytes(131072, DTYPE), mixer.d_k * mixer.d_v
