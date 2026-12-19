"""Allowed-key matrices and cache contents, taken from the real mixers.

Nothing here draws. Each function builds a small seeded mixer from ``attnlab`` and reads the
pattern out of the mixer itself: the position-only ``_mask`` hook, the ``_refine_mask`` hook
(captured while a real forward pass runs), ``NSA.branch_outputs`` and ``CSA._select``. Where a
mechanism cannot be read out honestly the function says so and uses the documented rule; today
that is one case, the compressed-entry shading of CSA and NSA, noted where it happens.

Weights are random (seed 0), so a content-based pattern (top-k, MoBA, DSA, CSA) shows how the
rule behaves, not what a trained model would pick.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

import attnlab.attention
import attnlab.positional  # noqa: F401  (same, for the positional schemes)
from attnlab.attention.base import Mixer, MixerConfig
from attnlab.attention.core import build_mask
from attnlab.attention.csa import CSA
from attnlab.attention.mha import MHA
from attnlab.attention.moba import MoBA
from attnlab.attention.nsa import NSA
from attnlab.attention.registry import build_mixer
from attnlab.positional.registry import build_positional
from attnlab.utils import set_seed

SEED = 0

#: Small shapes: the figures show the rule, not a trained model.
CFG = MixerConfig(d_model=32, n_heads=4, n_kv_heads=2, head_dim=8, n_layers=2, max_seq_len=64)


def make_mixer(
    name: str, *, cfg: MixerConfig = CFG, positional: str = "nope", **kwargs: Any
) -> Mixer:
    """A seeded, eval-mode mixer with the given options (no positional scheme by default)."""
    set_seed(SEED)
    pos = build_positional(
        positional,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        head_dim=cfg.head_dim,
        max_seq_len=cfg.max_seq_len,
    )
    return build_mixer(name, cfg, pos, 0, **kwargs).eval()


def make_mha(name: str, **kwargs: Any) -> MHA:
    """Like :func:`make_mixer` for a mixer built on :class:`MHA` (it has the ``_mask`` hook)."""
    mixer = make_mixer(name, **kwargs)
    assert isinstance(mixer, MHA)
    return mixer


def seeded_input(T: int, cfg: MixerConfig = CFG, seed: int = SEED) -> Tensor:
    """``[1, T, d_model]`` Gaussian input from a private generator."""
    g = torch.Generator().manual_seed(seed)
    return torch.randn(1, T, cfg.d_model, generator=g)


def _capture(mixer: Mixer, method: str, x: Tensor) -> Tensor:
    """Run ``mixer`` on ``x`` and return what its hook ``method`` returned (last call)."""
    seen: list[Tensor] = []
    original = getattr(mixer, method)

    def wrapper(*args: Any, **kwargs: Any) -> Tensor:
        out = original(*args, **kwargs)
        seen.append(out)
        return out

    setattr(mixer, method, wrapper)
    try:
        with torch.no_grad():
            mixer(x, torch.arange(x.shape[1]))
    finally:
        delattr(mixer, method)
    return seen[-1]


def _first_head(mask: Tensor) -> Tensor:
    """Reduce a mask broadcastable to ``[B, H, Tq, Tk]`` to ``[Tq, Tk]`` (batch 0, head 0)."""
    while mask.dim() > 2:
        mask = mask[0]
    return mask


@dataclass
class Pattern:
    """A ``T x T`` grid of read levels in ``[0, 1]`` (0 = not read) plus how many keys are read."""

    levels: Tensor
    reads: int
    causal_cells: int
    note: str = ""
    layers: dict[str, Tensor] = field(default_factory=dict)
    summaries: int = 0  # reads of compressed entries (not single keys), summed over queries

    @property
    def share(self) -> float:
        return self.reads / self.causal_cells


def _from_mask(mask: Tensor, note: str = "") -> Pattern:
    T = mask.shape[0]
    causal = torch.ones(T, T, dtype=torch.bool).tril()
    allowed = mask & causal
    return Pattern(
        levels=allowed.float(),
        reads=int(allowed.sum()),
        causal_cells=int(causal.sum()),
        note=note,
    )


def full_causal(T: int) -> Pattern:
    """``MHA._mask``: the plain causal mask."""
    m = make_mha("mha")
    pos = torch.arange(T)
    return _from_mask(m._mask(pos, pos), "MHA._mask")


def sliding_window(T: int, window: int) -> Pattern:
    """``SlidingWindow._mask`` with the given window."""
    m = make_mha("sliding_window", window=window)
    pos = torch.arange(T)
    return _from_mask(m._mask(pos, pos), "SlidingWindow._mask")


def streaming(T: int, n_sink: int, window: int) -> Pattern:
    """``StreamingSink._mask``: the first ``n_sink`` tokens plus a window."""
    m = make_mha("streaming_sink", n_sink=n_sink, window=window)
    pos = torch.arange(T)
    return _from_mask(m._mask(pos, pos), "StreamingSink._mask")


def sparse_strided(T: int, stride: int) -> Pattern:
    """``SparseStrided._mask``: the union of its two head groups (local and strided)."""
    m = make_mha("sparse_strided", stride=stride)
    pos = torch.arange(T)
    per_head = m._mask(pos, pos)  # [H, T, T]: half the heads local, half strided
    return _from_mask(per_head.any(dim=0), "SparseStrided._mask, union of the two head groups")


def top_k(T: int, k: int) -> Pattern:
    """``TopK._refine_mask`` on seeded input, head 0."""
    m = make_mixer("topk", k=k)
    return _from_mask(
        _first_head(_capture(m, "_refine_mask", seeded_input(T))), "TopK._refine_mask"
    )


def moba(T: int, block_size: int, k: int) -> Pattern:
    """``MoBA._refine_mask`` on seeded input, head 0."""
    m = make_mixer("moba", block_size=block_size, top_k=k)
    return _from_mask(
        _first_head(_capture(m, "_refine_mask", seeded_input(T))), "MoBA._refine_mask"
    )


def dsa(T: int, k: int) -> Pattern:
    """``DSA._refine_mask`` (the lightning indexer's choice) on seeded input."""
    m = make_mixer("dsa", top_k=k, indexer_heads=2, indexer_dim=8)
    return _from_mask(_first_head(_capture(m, "_refine_mask", seeded_input(T))), "DSA._refine_mask")


#: Level of the three NSA branches and the CSA entries in a hero grid (window is the strongest).
NSA_LEVELS = {"cmp": 0.28, "slc": 0.62, "win": 1.0}


def nsa(T: int, **kwargs: Any) -> Pattern:
    """Union of the three NSA branches.

    ``selected`` and the window come from the mixer (``NSA.branch_outputs(...).selected`` and
    ``build_mask(window=...)``, the same call ``NSA`` itself makes). The compressed branch has
    no per-token mask in the code (it attends over compressed blocks); the documented rule
    "block i is visible once its last token is" is applied here to shade the span
    ``[i * d, i * d + l)`` of every visible block.
    """
    m = make_mixer("nsa", **kwargs)
    assert isinstance(m, NSA)
    pos = torch.arange(T)
    with torch.no_grad():
        parts = m.branch_outputs(seeded_input(T), pos)
    causal = build_mask(pos, pos)
    block_of_key = pos // m.select_block
    slc = parts.selected[0, 0][:, block_of_key] & causal  # group 0
    win = build_mask(pos, pos, window=m.window)
    cmp_ = torch.zeros(T, T, dtype=torch.bool)
    n_cmp = max(0, (T - m.compress_block) // m.compress_stride + 1)
    for i in range(n_cmp):
        start, end = i * m.compress_stride, i * m.compress_stride + m.compress_block
        visible = pos >= end - 1  # queries that can see compressed block i
        cmp_[visible[:, None] & ((pos >= start) & (pos < end))[None, :]] = True
    cmp_ &= causal
    levels = torch.zeros(T, T)
    for name, layer in (("cmp", cmp_), ("slc", slc), ("win", win)):
        levels = torch.where(layer, torch.full_like(levels, NSA_LEVELS[name]), levels)
    # Raw keys read, plus one compressed entry per compressed block the query can see.
    visible_blocks = sum(
        int(((torch.arange(n_cmp) * m.compress_stride + m.compress_block - 1) <= t).sum())
        for t in range(T)
    )
    reads = int((slc | win).sum())
    return Pattern(
        levels=levels,
        reads=reads,
        causal_cells=int(causal.sum()),
        note="NSA.branch_outputs().selected, build_mask(window), compressed spans by the rule",
        layers={"cmp": cmp_, "slc": slc, "win": win},
        summaries=visible_blocks,
    )


def csa(T: int, **kwargs: Any) -> Pattern:
    """CSA: the window plus the entries ``CSA._select`` picked, shaded over the tokens they cover.

    ``chosen`` is captured from ``CSA._select`` during a real forward pass. An entry summarises
    its own block of ``m`` tokens and the block before it (two overlapping streams); only the
    own block is shaded, to keep the picture readable.
    """
    m = make_mixer("csa", **kwargs)
    assert isinstance(m, CSA)
    chosen = _capture(m, "_select", seeded_input(T))[0]  # [T, n_entries]
    pos = torch.arange(T)
    causal = build_mask(pos, pos)
    win = build_mask(pos, pos, window=m.window)
    entries = torch.zeros(T, T, dtype=torch.bool)
    for i in range(chosen.shape[-1]):
        span = (pos >= i * m.m) & (pos < (i + 1) * m.m)
        entries |= chosen[:, i][:, None] & span[None, :]
    entries &= causal
    levels = torch.zeros(T, T)
    levels = torch.where(entries, torch.full_like(levels, 0.55), levels)
    levels = torch.where(win, torch.ones_like(levels), levels)
    reads = int(win.sum())  # raw keys; each chosen entry is one more read of a summary
    return Pattern(
        levels=levels,
        reads=reads,
        causal_cells=int(causal.sum()),
        note="CSA._select captured; own-block span of each chosen entry; window from build_mask",
        layers={"entries": entries, "win": win & causal},
        summaries=int(chosen.sum()),
    )


# --- block selection (sparse family) -------------------------------------------------------


@dataclass
class BlockSelection:
    """What MoBA's gate and NSA's selection pick for each query of a seeded sequence."""

    T: int
    moba_block: int
    moba_top_k: int
    moba_scores: Tensor  # [T, n_blocks] eq. 6 scores for head 0 (own block +inf, future -inf)
    moba_chosen: Tensor  # [T, n_blocks] bool
    nsa_block: int
    nsa_chosen: Tensor  # [T, n_blocks] bool, KV group 0
    nsa_scores: Tensor  # [T, n_blocks] block scores the selection ranked (group-summed), KV group 0


def block_selection(
    T: int, moba_block: int, moba_top_k: int, nsa_block: int, **nsa: Any
) -> BlockSelection:
    """Read MoBA's gate scores and both mixers' block choices from real forward passes."""
    x = seeded_input(T)
    pos = torch.arange(T)
    mo = make_mixer("moba", block_size=moba_block, top_k=moba_top_k)
    assert isinstance(mo, MoBA)
    captured: dict[str, Tensor] = {}
    gate = mo.gate_scores

    def spy(q: Tensor, keys: Tensor, q_pos: Tensor) -> Tensor:
        out = gate(q, keys, q_pos)
        captured["scores"] = out
        return out

    mo.gate_scores = spy  # type: ignore[method-assign]
    chosen = _first_head(_capture(mo, "_refine_mask", x))  # [T, T] token mask of head 0
    scores = captured["scores"][0, 0]  # [T, n_blocks]
    block_of_key = pos // moba_block
    n_blocks = scores.shape[-1]
    moba_chosen = torch.zeros(T, n_blocks, dtype=torch.bool)
    for b in range(n_blocks):
        moba_chosen[:, b] = chosen[:, block_of_key == b].any(dim=-1)
    ns = make_mixer("nsa", select_block=nsa_block, **nsa)
    assert isinstance(ns, NSA)
    with torch.no_grad():
        parts = ns.branch_outputs(x, pos)
    from attnlab.attention.nsa import selection_scores

    n_blocks_nsa = parts.selected.shape[-1]
    group = ns.cfg.n_heads // ns.n_kv_heads
    p_slc = selection_scores(
        parts.p_cmp.float(),
        compress_block=ns.compress_block,
        compress_stride=ns.compress_stride,
        select_block=ns.select_block,
        n_select_blocks=n_blocks_nsa,
    )  # [1, H, T, n_blocks]: what NSA._select ranks after summing over the heads of a group
    p_group = p_slc.view(1, ns.n_kv_heads, group, T, n_blocks_nsa).sum(dim=2)[0, 0]
    return BlockSelection(
        T=T,
        moba_block=moba_block,
        moba_top_k=moba_top_k,
        moba_scores=scores,
        moba_chosen=moba_chosen,
        nsa_block=nsa_block,
        nsa_chosen=parts.selected[0, 0],
        nsa_scores=p_group,
    )
