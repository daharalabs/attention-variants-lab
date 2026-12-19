"""Shared test configuration for every registered mixer (a plain module, no pytest imports).

``tests/conftest.py`` re-exports these names, and ``scripts/make_goldens.py`` imports them
directly (it cannot import a conftest). Every mixer added to the lab opts in here:
``test_every_mixer_has_test_kwargs`` fails until its entry exists.
"""

from __future__ import annotations

from typing import Any

from attnlab.attention.base import Mixer, MixerConfig
from attnlab.attention.registry import build_mixer, mixer_class
from attnlab.positional.registry import build_positional
from attnlab.utils import set_seed

# Small keyword arguments per registered mixer. Test sequences are T = 13 tokens, so windows,
# chunks and blocks are chosen small enough (for example 4) that T crosses their boundaries
# without being a multiple of them. Each mixer's task adds its own entry.
MIXER_TEST_KWARGS: dict[str, dict[str, Any]] = {
    "mha": {},
    "gqa": {},
    "mqa": {},
    "mla": {},
    "linear": {"chunk_size": 4},
    "gla": {"chunk_size": 4},
    "deltanet": {"chunk_size": 4, "conv_size": 4},
    "gated_deltanet": {"chunk_size": 4, "conv_size": 4},
    "kda": {"chunk_size": 4, "conv_size": 4},
    "sliding_window": {"window": 4},
    "sliding_window_sink": {"window": 4},
    "streaming_sink": {"n_sink": 2, "window": 4},
    "sparse_strided": {"stride": 4},
    "sparse_fixed": {"stride": 4, "n_summary": 2},
    "topk": {"k": 3},
    "gated_attention": {},
    "diff": {},
    "moba": {"block_size": 4, "top_k": 2},
    "dsa": {"top_k": 4, "indexer_heads": 2, "indexer_dim": 8},
    "nsa": {
        "compress_block": 4,
        "compress_stride": 2,
        "select_block": 4,
        "n_select": 4,
        "window": 4,
    },
    "csa": {"compress_ratio": 4, "indexer_heads": 2, "indexer_dim": 8, "top_k": 2, "window": 4},
}


# Keyword arguments per registered positional scheme (see test_positional_contract.py).
# Every scheme added to the lab needs an entry (``test_every_positional_has_test_kwargs``).
POSITIONAL_TEST_KWARGS: dict[str, dict[str, Any]] = {
    "rope": {},
    "nope": {},
    "sinusoidal": {},
    "learned": {},
    "alibi": {},
    "t5": {},
    "shaw": {"max_relative": 4},  # T = 13 exceeds the clip, so the shared outer vector is used
    "rope_pi": {"scale": 2.0, "original_len": 16},
    "rope_ntk": {"scale": 2.0, "original_len": 16},
    # original_len >= T = 13, so the contract's decode check is meaningful where it runs
    "rope_dynamic_ntk": {"scale": 2.0, "original_len": 16},
    "rope_yarn": {"scale": 4.0, "original_len": 8},
}


def positional_for(mixer_class: type[Mixer]) -> str:
    """The positional scheme a "for every mixer" test pairs with ``mixer_class``.

    RoPE when the mixer applies rotary positions itself, otherwise no positional encoding.
    """
    return "rope" if "rotary" in mixer_class.accepts else "nope"


# Golden-output comparisons (tests/regression/test_golden_outputs.py) run across operating
# systems and BLAS builds, so the default absolute tolerance is loose enough for float32
# matmul reordering. A task tightens an entry only where it demonstrably holds; chunked or
# solve_triangular kernels may need a looser one.
DEFAULT_GOLDEN_ATOL = 1e-5
GOLDEN_ATOL: dict[str, float] = {}

GOLDEN_SEED = 1234
GOLDEN_CFG = MixerConfig(
    d_model=32, n_heads=4, n_kv_heads=2, head_dim=8, n_layers=2, max_seq_len=64
)


def build_golden_mixer(name: str) -> Mixer:
    """The mixer a golden file was produced from: seeded, float32, pinned test kwargs."""
    set_seed(GOLDEN_SEED)
    cfg = GOLDEN_CFG
    pos = build_positional(
        positional_for(mixer_class(name)),
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        head_dim=cfg.head_dim,
        max_seq_len=cfg.max_seq_len,
    )
    return build_mixer(name, cfg, pos, 0, **MIXER_TEST_KWARGS[name]).eval()
