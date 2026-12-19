"""Tests for MoBA (mixture of block attention): mean-pooled block gate, top-k block selection."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from _naive import naive_selected_attention
from attnlab.attention.base import Mixer
from attnlab.attention.core import build_mask
from attnlab.attention.moba import MoBA

pytestmark = pytest.mark.unit

MakeMixer = Callable[..., Mixer]


def _moba(mixer: Mixer) -> MoBA:
    assert isinstance(mixer, MoBA)
    return mixer


def _forward(mixer: Mixer, x: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        y, _ = mixer(x, torch.arange(x.shape[1]))
    return y


def _rotated_qk(mixer: MoBA, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The mixer's rotated ``q [B, H, T, d]`` and ``k [B, H_kv, T, d]``, written out here."""
    B, T, _ = x.shape
    H, d = mixer.cfg.n_heads, mixer.cfg.head_dim
    positions = torch.arange(T)
    with torch.no_grad():
        q = mixer.W_q(x).view(B, T, H, d).transpose(1, 2)
        k = mixer.W_k(x).view(B, T, mixer.n_kv_heads, d).transpose(1, 2)
        return mixer.pos.rotate(q, positions), mixer.pos.rotate(k, positions)


def _naive_gate(mixer: MoBA, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Eq. 6 as plain loops: ``[B, H, T, n_blocks]`` with +inf own block, -inf future blocks."""
    B, H, T, _ = q.shape
    bs = mixer.block_size
    n_blocks = -(-T // bs)
    group = H // mixer.n_kv_heads
    out = torch.zeros(B, H, T, n_blocks, dtype=q.dtype)
    for b in range(B):
        for h in range(H):
            for t in range(T):
                for i in range(n_blocks):
                    if i == t // bs:
                        out[b, h, t, i] = float("inf")
                    elif i > t // bs:
                        out[b, h, t, i] = float("-inf")
                    else:
                        pooled = k[b, h // group, i * bs : (i + 1) * bs].mean(dim=0)
                        out[b, h, t, i] = (q[b, h, t] * pooled).sum()
    return out


def _naive_blocks(mixer: MoBA, gate_row: torch.Tensor, own: int) -> list[int]:
    """Blocks one query reads: its own plus the best ``top_k - 1`` past ones (ties: earlier)."""
    past = sorted(range(own), key=lambda i: (-float(gate_row[i]), i))
    return sorted([*past[: mixer.top_k - 1], own])


def test_gate_scores_match_mean_pool(make_mixer: MakeMixer):
    mixer = _moba(make_mixer("moba")).double()
    x = torch.randn(2, 13, 32, dtype=torch.float64)  # 13 = 3 full blocks + a partial one
    q, k = _rotated_qk(mixer, x)
    with torch.no_grad():
        got = mixer.gate_scores(q, k, torch.arange(13))
    expected = _naive_gate(mixer, q, k)
    assert got.shape == expected.shape == (2, mixer.cfg.n_heads, 13, 4)
    torch.testing.assert_close(got, expected, atol=1e-10, rtol=0)  # infs must also agree


def test_fixed_selection_equals_dense_masked(make_mixer: MakeMixer):
    """(#8 scope addition) a fixed gate is the dense causal mask over the chosen blocks."""
    mixer = _moba(make_mixer("moba")).double()
    T, bs = 13, mixer.block_size
    blocks = torch.tensor([[True, False, True, False]] * 13)  # blocks 0 and 2, every query
    mixer.selection_override = blocks
    x = torch.randn(2, T, 32, dtype=torch.float64)

    def select(h: int, i: int, scores: torch.Tensor) -> list[int]:
        return [j for j in range(i + 1) if bool(blocks[i, j // bs])]

    expected = naive_selected_attention(mixer, x, select)
    torch.testing.assert_close(_forward(mixer, x), expected, atol=1e-10, rtol=0)


def test_current_block_always_selected(make_mixer: MakeMixer):
    mixer = _moba(make_mixer("moba", top_k=2))
    T, bs = 13, mixer.block_size
    x = torch.randn(2, T, 32)
    q, k = _rotated_qk(mixer, x)
    causal = build_mask(torch.arange(T), torch.arange(T))
    with torch.no_grad():
        keep = mixer._refine_mask(q, k, None, causal, q_pos=torch.arange(T))  # [B, H, T, T]
    for t in range(T):
        own = t // bs
        own_keys = [j for j in range(t + 1) if j // bs == own]
        assert bool(keep[..., t, own_keys].all())  # the whole causal part of the own block
        read_blocks = {j // bs for j in range(T) if bool(keep[0, 0, t, j])}
        assert own in read_blocks
        assert len(read_blocks) == min(2, own + 1)  # the own block counts toward top_k
    assert not bool((keep & ~causal).any())  # never reads the future


def test_top_k_one_is_block_local_attention(make_mixer: MakeMixer):
    """With ``top_k = 1`` the own block is the only one: causal attention inside each block."""
    mixer = _moba(make_mixer("moba", top_k=1)).double()
    x = torch.randn(1, 13, 32, dtype=torch.float64)
    bs = mixer.block_size

    def select(h: int, i: int, scores: torch.Tensor) -> list[int]:
        return [j for j in range(i + 1) if j // bs == i // bs]

    torch.testing.assert_close(
        _forward(mixer, x), naive_selected_attention(mixer, x, select), atol=1e-10, rtol=0
    )


@pytest.mark.parametrize(("T", "top_k"), [(9, 3), (12, 3), (13, 64)])
def test_fewer_past_blocks_than_k_equals_full_causal(make_mixer: MakeMixer, T: int, top_k: int):
    """Every query has at most ``top_k`` causal blocks, so the gate drops nothing (no NaN)."""
    mixer = _moba(make_mixer("moba", top_k=top_k))
    full = make_mixer("gqa")
    full.load_state_dict(mixer.state_dict())
    x = torch.randn(2, T, 32)
    got = _forward(mixer, x)
    assert bool(torch.isfinite(got).all())
    torch.testing.assert_close(got, _forward(full, x), atol=1e-6, rtol=1e-6)


def test_moba_odd_length_matches_dense(make_mixer: MakeMixer):
    """T = 13 with block 4: the partial last block, real gate, against an independent loop."""
    mixer = _moba(make_mixer("moba")).double()
    x = torch.randn(2, 13, 32, dtype=torch.float64)
    bs = mixer.block_size
    q, k = _rotated_qk(mixer, x)
    gate = _naive_gate(mixer, q, k)

    def select(h: int, i: int, scores: torch.Tensor) -> list[int]:
        blocks = _naive_blocks(mixer, gate[0, h, i], i // bs)
        return [j for j in range(i + 1) if j // bs in blocks]

    # naive_selected_attention loops over the batch with one selector: use a batch of one.
    expected = naive_selected_attention(mixer, x[:1], select)
    torch.testing.assert_close(_forward(mixer, x[:1]), expected, atol=1e-10, rtol=0)


def test_selection_actually_restricts(make_mixer: MakeMixer):
    mixer = _moba(make_mixer("moba", top_k=1))
    full = make_mixer("gqa")
    full.load_state_dict(mixer.state_dict())
    x = torch.randn(1, 13, 32)
    assert not torch.allclose(_forward(mixer, x), _forward(full, x), atol=1e-4)


def test_gqa_heads_share_pooled_keys(make_mixer: MakeMixer):
    """With ``n_kv_heads < n_heads`` each query head still scores against its group's keys."""
    mixer = _moba(make_mixer("moba")).double()
    assert mixer.n_kv_heads < mixer.cfg.n_heads
    x = torch.randn(1, 13, 32, dtype=torch.float64)
    q, k = _rotated_qk(mixer, x)
    with torch.no_grad():
        got = mixer.gate_scores(q, k, torch.arange(13))
    torch.testing.assert_close(got, _naive_gate(mixer, q, k), atol=1e-10, rtol=0)


def test_mha_options_are_forwarded(make_mixer: MakeMixer):
    """A dropped keyword would leave the module without its parameters; the numeric effect of
    ``logit_scale`` is checked for every MHA subclass in ``test_mha_option_contract.py``."""
    mixer = _moba(make_mixer("moba", qk_norm=True, sink_logit=True, logit_scale=2.0))
    assert mixer.q_norm is not None and mixer.k_norm is not None
    assert mixer.sink_logit is not None and mixer.sink_logit.shape == (mixer.cfg.n_heads,)
    assert mixer.logit_scale == 2.0
    x = torch.randn(1, 13, 32)
    assert bool(torch.isfinite(_forward(mixer, x)).all())


@pytest.mark.parametrize("bad", [{"block_size": 0}, {"top_k": 0}])
def test_invalid_arguments_raise(make_mixer: MakeMixer, bad: dict[str, int]):
    with pytest.raises(ValueError, match=next(iter(bad))):
        make_mixer("moba", **bad)


def test_cache_is_the_full_kv_cache(make_mixer: MakeMixer):
    mixer = _moba(make_mixer("moba"))
    gqa = make_mixer("gqa")
    assert mixer.cache_bytes(100, torch.float32) == gqa.cache_bytes(100, torch.float32)
