"""Tests for naive top-k attention."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from _naive import naive_selected_attention
from attnlab.attention.base import Mixer, MixerConfig
from attnlab.attention.mha import MHA
from attnlab.attention.registry import build_mixer
from attnlab.attention.topk import TopK
from attnlab.positional.base import NoPE

pytestmark = pytest.mark.unit

MakeMixer = Callable[..., Mixer]


def _topk(mixer: Mixer) -> TopK:
    assert isinstance(mixer, TopK)
    return mixer


def _forward(mixer: Mixer, x: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        y, _ = mixer(x, torch.arange(x.shape[1]))
    return y


def test_topk_matches_dense_masked_reference(make_mixer: MakeMixer):
    mixer = _topk(make_mixer("topk", k=3)).double()
    x = torch.randn(2, 11, 32, dtype=torch.float64)

    def select(h: int, i: int, scores: torch.Tensor) -> list[int]:
        # Keep the k largest scores among keys 0..i (all of them if there are fewer than k).
        return scores.topk(min(3, i + 1)).indices.tolist()

    expected = naive_selected_attention(mixer, x, select)
    torch.testing.assert_close(_forward(mixer, x), expected, atol=1e-10, rtol=0)


@pytest.mark.parametrize("k", [13, 64])
def test_topk_ge_T_equals_full_causal(make_mixer: MakeMixer, k: int):
    """With no more than ``k`` causal keys the restriction is vacuous: same as GQA."""
    mixer = _topk(make_mixer("topk", k=k))
    full = make_mixer("gqa")
    full.load_state_dict(mixer.state_dict())
    x = torch.randn(2, 13, 32)
    torch.testing.assert_close(_forward(mixer, x), _forward(full, x), atol=1e-6, rtol=1e-6)


def test_topk_actually_restricts(make_mixer: MakeMixer):
    mixer = _topk(make_mixer("topk", k=2))
    full = make_mixer("gqa")
    full.load_state_dict(mixer.state_dict())
    x = torch.randn(1, 13, 32)
    assert not torch.allclose(_forward(mixer, x), _forward(full, x), atol=1e-4)


def test_topk_selection_matches_full_in_decode(make_mixer: MakeMixer):
    mixer = _topk(make_mixer("topk", k=3))
    x = torch.randn(2, 13, 32)
    full = _forward(mixer, x)
    cache = mixer.init_cache(2, torch.device("cpu"), x.dtype)
    steps = []
    for t in range(13):
        y, cache = mixer(x[:, t : t + 1], torch.tensor([t]), cache)
        steps.append(y)
    torch.testing.assert_close(torch.cat(steps, dim=1), full, atol=1e-5, rtol=1e-5)


def test_topk_selects_k_keys_per_row(make_mixer: MakeMixer):
    """Each row keeps ``min(k, number of causal keys)`` keys, all causal."""
    mixer = _topk(make_mixer("topk", k=3))
    T = 9
    q = torch.randn(2, 4, T, 8)
    keys = torch.randn(2, 2, T, 8)
    pos = torch.arange(T)
    causal = pos[None, :] <= pos[:, None]
    chosen = mixer._refine_mask(q, keys, None, causal)
    assert chosen.shape == (2, 4, T, T)
    assert not (chosen & ~causal).any()
    expected = torch.minimum(causal.sum(-1), torch.tensor(3))
    assert (chosen.sum(-1) == expected).all()


def test_topk_selection_includes_positional_bias(make_mixer: MakeMixer):
    """Selection ranks scores after the positional bias, so a large bias wins a slot."""
    mixer = _topk(make_mixer("topk", k=1))
    T = 6
    q = torch.zeros(1, 4, T, 8)  # all content scores equal (zero)
    keys = torch.zeros(1, 2, T, 8)
    bias = torch.zeros(1, 4, T, T)
    bias[..., 0] = 1.0  # prefer key 0
    pos = torch.arange(T)
    chosen = mixer._refine_mask(q, keys, bias, pos[None, :] <= pos[:, None])
    assert chosen[..., 0].all()
    assert chosen.sum(-1).eq(1).all()


def test_topk_rejects_non_positive_k(tiny_mixer_cfg: MixerConfig):
    with pytest.raises(ValueError, match="k must"):
        build_mixer(
            "topk", tiny_mixer_cfg, NoPE(d_model=32, n_heads=4, head_dim=8, max_seq_len=64), 0, k=0
        )


def test_default_refine_mask_leaves_mha_unchanged(make_mixer: MakeMixer):
    """The MHA hook is the identity, so every other mixer sees exactly its own mask."""
    mixer = make_mixer("gqa")
    assert isinstance(mixer, MHA)
    mask = torch.ones(5, 5, dtype=torch.bool).tril()
    assert mixer._refine_mask(torch.zeros(1, 4, 5, 8), torch.zeros(1, 2, 5, 8), None, mask) is mask


def test_topk_sdpa_fast_path_matches_reference(make_mixer: MakeMixer):
    ref = make_mixer("topk")
    fast = make_mixer("topk", impl="sdpa")
    fast.load_state_dict(ref.state_dict())
    x = torch.randn(2, 13, 32)
    torch.testing.assert_close(_forward(fast, x), _forward(ref, x), atol=1e-5, rtol=1e-5)
