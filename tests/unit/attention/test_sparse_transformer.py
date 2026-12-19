"""Tests for the Sparse Transformer strided and fixed patterns."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from _kwargs import MIXER_TEST_KWARGS
from _naive import Selector, naive_selected_attention
from attnlab.attention.base import Mixer, MixerConfig
from attnlab.attention.mha import MHA
from attnlab.attention.registry import build_mixer
from attnlab.attention.sparse_transformer import SparseFixed, SparseStrided
from attnlab.positional.base import NoPE

pytestmark = pytest.mark.unit

MakeMixer = Callable[..., Mixer]
HEADS = 4  # the tiny test config: heads 0-1 use pattern A, heads 2-3 pattern B


def _nope(d_model: int = 32, n_heads: int = 4) -> NoPE:
    return NoPE(d_model=d_model, n_heads=n_heads, head_dim=8, max_seq_len=64)


def _strided_selector(stride: int) -> Selector:
    """The sets of Child et al. Sec. 4.2, written out per head (A: first half, B: second)."""

    def select(h: int, i: int, scores: torch.Tensor) -> list[int]:
        if h < HEADS // 2:  # A_i = {max(0, i - l), ..., i}
            return list(range(max(0, i - stride), i + 1))
        return [j for j in range(i + 1) if (i - j) % stride == 0]  # B_i

    return select


def _fixed_selector(stride: int, n_summary: int) -> Selector:
    """Sec. 4.2 fixed sets: own block (A), the last ``c`` columns of every block (B)."""

    def select(h: int, i: int, scores: torch.Tensor) -> list[int]:
        if h < HEADS // 2:
            return [j for j in range(i + 1) if j // stride == i // stride]
        return [j for j in range(i + 1) if j % stride >= stride - n_summary]

    return select


def _forward(mixer: Mixer, x: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        y, _ = mixer(x, torch.arange(x.shape[1]))
    return y


def test_strided_matches_dense_masked_reference(make_mixer: MakeMixer):
    mixer = make_mixer("sparse_strided", stride=4).double()
    assert isinstance(mixer, SparseStrided)
    x = torch.randn(2, 11, 32, dtype=torch.float64)
    expected = naive_selected_attention(mixer, x, _strided_selector(4))
    torch.testing.assert_close(_forward(mixer, x), expected, atol=1e-10, rtol=0)


def test_fixed_matches_dense_masked_reference(make_mixer: MakeMixer):
    mixer = make_mixer("sparse_fixed", stride=4, n_summary=2).double()
    assert isinstance(mixer, SparseFixed)
    x = torch.randn(2, 11, 32, dtype=torch.float64)
    expected = naive_selected_attention(mixer, x, _fixed_selector(4, 2))
    torch.testing.assert_close(_forward(mixer, x), expected, atol=1e-10, rtol=0)


@pytest.mark.parametrize("name", ["sparse_strided", "sparse_fixed"])
def test_fixed_pattern_partial_last_block(make_mixer: MakeMixer, name: str):
    """T = 13 with stride 4: the last block holds one token, which must still be exact."""
    mixer = make_mixer(name, stride=4, **({"n_summary": 2} if name == "sparse_fixed" else {}))
    assert isinstance(mixer, MHA)
    mixer = mixer.double()
    selector = _strided_selector(4) if name == "sparse_strided" else _fixed_selector(4, 2)
    x = torch.randn(1, 13, 32, dtype=torch.float64)
    torch.testing.assert_close(
        _forward(mixer, x), naive_selected_attention(mixer, x, selector), atol=1e-10, rtol=0
    )


def test_fixed_block_tail_reads_summary_columns_of_earlier_blocks(make_mixer: MakeMixer):
    mixer = make_mixer("sparse_fixed", stride=4, n_summary=2)
    assert isinstance(mixer, SparseFixed)
    pos = torch.arange(13)
    mask = mixer._mask(pos, pos)
    assert mask.shape == (HEADS, 13, 13)
    # Query 12 is alone in its block: head A reads only itself, head B the summary columns
    # (positions 2, 3, 6, 7, 10, 11) of the earlier blocks.
    assert mask[0, 12].nonzero().flatten().tolist() == [12]
    assert mask[2, 12].nonzero().flatten().tolist() == [2, 3, 6, 7, 10, 11]


def test_fixed_query_without_visible_summary_outputs_zero_not_nan(make_mixer: MakeMixer):
    """Head B of the fixed pattern is empty for the first ``l - c`` positions of block 0."""
    mixer = make_mixer("sparse_fixed", stride=4, n_summary=2)
    assert isinstance(mixer, SparseFixed)
    pos = torch.arange(8)
    assert not mixer._mask(pos, pos)[2, :2].any()
    y = _forward(mixer, torch.randn(1, 8, 32))
    assert torch.isfinite(y).all()


@pytest.mark.parametrize("name", ["sparse_strided", "sparse_fixed"])
def test_odd_heads_rejected(name: str):
    cfg = MixerConfig(d_model=24, n_heads=3, n_kv_heads=3, head_dim=8, n_layers=2, max_seq_len=64)
    with pytest.raises(ValueError, match="even"):
        build_mixer(name, cfg, _nope(24, 3), 0, **MIXER_TEST_KWARGS[name])


def test_invalid_pattern_arguments_rejected(tiny_mixer_cfg: MixerConfig):
    for kwargs in ({"stride": 0}, {"stride": 4, "n_summary": 0}, {"stride": 4, "n_summary": 5}):
        with pytest.raises(ValueError):
            build_mixer("sparse_fixed", tiny_mixer_cfg, _nope(), 0, **kwargs)
    with pytest.raises(ValueError, match="stride"):
        build_mixer("sparse_strided", tiny_mixer_cfg, _nope(), 0, stride=0)


@pytest.mark.parametrize("name", ["sparse_strided", "sparse_fixed"])
def test_cache_is_dense_full_kv(make_mixer: MakeMixer, name: str):
    """The patterns save compute, not cache: the cache holds every token."""
    mixer = make_mixer(name, stride=4)
    cache = mixer.init_cache(1, torch.device("cpu"), torch.float32)
    _, cache = mixer(torch.randn(1, 13, 32), torch.arange(13), cache)
    assert cache is not None
    assert cache.nbytes() == mixer.cache_bytes(13, torch.float32)
    assert mixer.cache_bytes(13, torch.float32) == make_mixer("gqa").cache_bytes(13, torch.float32)


@pytest.mark.parametrize("name", ["sparse_strided", "sparse_fixed"])
def test_sdpa_fast_path_matches_reference(make_mixer: MakeMixer, name: str):
    """The per-head ``[H, Tq, Tk]`` mask also goes through PyTorch's fused kernel."""
    ref = make_mixer(name)
    fast = make_mixer(name, impl="sdpa")
    fast.load_state_dict(ref.state_dict())
    x = torch.randn(2, 13, 32)
    torch.testing.assert_close(_forward(fast, x), _forward(ref, x), atol=1e-5, rtol=1e-5)
