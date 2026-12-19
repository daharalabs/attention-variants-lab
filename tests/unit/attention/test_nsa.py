"""Tests for native sparse attention (compressed, selected and window branches, learned gate).

The reference checks (``_naive_nsa``) are written as plain loops over batch, head and query
from the paper's definitions; they use the mixer's weights but none of its masking, block or
selection code.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import pytest
import torch

from attnlab.attention.base import Mixer, MixerConfig
from attnlab.attention.nsa import NSA, selection_scores
from attnlab.positional.base import NoPE

pytestmark = pytest.mark.unit

MakeMixer = Callable[..., Mixer]


def _nsa(mixer: Mixer) -> NSA:
    assert isinstance(mixer, NSA)
    # The position embeddings start at zero; give them values so the tests exercise them.
    gen = torch.Generator().manual_seed(11)
    with torch.no_grad():
        mixer.cmp_pos_k.copy_(torch.randn(mixer.cmp_pos_k.shape, generator=gen))
        mixer.cmp_pos_v.copy_(torch.randn(mixer.cmp_pos_v.shape, generator=gen))
    return mixer


def _x(t: int, batch: int = 2, seed: int = 3) -> torch.Tensor:
    return torch.randn(batch, t, 32, generator=torch.Generator().manual_seed(seed))


def _branches(mixer: NSA, x: torch.Tensor):
    with torch.no_grad():
        return mixer.branch_outputs(x, torch.arange(x.shape[1]))


# --- selection scores -----------------------------------------------------------------------


def test_selection_score_aggregation_overlap():
    # l = 4, d = 2, l' = 8: compressed block i covers tokens [2i, 2i + 4); selection block 0
    # covers [0, 8), block 1 covers [8, 16). Compressed blocks 0-3 overlap selection block 0
    # and blocks 3-6 overlap selection block 1 (block 3 = tokens 6..9 straddles the boundary).
    p_cmp = torch.tensor([1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0])
    p_slc = selection_scores(
        p_cmp, compress_block=4, compress_stride=2, select_block=8, n_select_blocks=2
    )
    assert torch.equal(p_slc, torch.tensor([1.0 + 2 + 4 + 8, 8.0 + 16 + 32 + 64]))


def test_aggregation_identity_when_blocks_equal():
    p_cmp = torch.rand(2, 3, 5, 6)  # [..., n_cmp]
    p_slc = selection_scores(
        p_cmp, compress_block=4, compress_stride=4, select_block=4, n_select_blocks=6
    )
    assert torch.equal(p_slc, p_cmp)


# --- the three branches against dense masked computations -------------------------------------


def _phi(mixer: NSA, which: str, blocks: torch.Tensor) -> torch.Tensor:
    """Compress ``blocks [l, d]`` with the learned position embedding and linear map."""
    pos = mixer.cmp_pos_k if which == "k" else mixer.cmp_pos_v
    lin = mixer.phi_k if which == "k" else mixer.phi_v
    return lin((blocks + pos).reshape(-1))


def _naive_nsa(mixer: NSA, x: torch.Tensor, override: Callable | None = None):
    """Per-branch outputs ``[B, H, T, d]`` and the final ``y`` from the paper's definitions."""
    B, T, _ = x.shape
    cfg = mixer.cfg
    H, Hkv, d = cfg.n_heads, mixer.n_kv_heads, cfg.head_dim
    G = H // Hkv
    L, S, Lp, n, w = (
        mixer.compress_block,
        mixer.compress_stride,
        mixer.select_block,
        mixer.n_select,
        mixer.window,
    )
    positions = torch.arange(T)

    def heads(lin: torch.nn.Module, n_heads: int, rotate: bool) -> torch.Tensor:
        t = lin(x).view(B, T, n_heads, d).transpose(1, 2)
        return mixer.pos.rotate(t, positions) if rotate else t

    with torch.no_grad():
        q = heads(mixer.W_q, H, True)
        k_cmp, v_cmp = heads(mixer.W_k_cmp, Hkv, True), heads(mixer.W_v_cmp, Hkv, False)
        k_slc, v_slc = heads(mixer.W_k_slc, Hkv, True), heads(mixer.W_v_slc, Hkv, False)
        k_win, v_win = heads(mixer.W_k_win, Hkv, True), heads(mixer.W_v_win, Hkv, False)
        gates = torch.sigmoid(mixer.W_g(x)).view(B, T, H, 3)

        o_cmp = torch.zeros(B, H, T, d)
        o_slc = torch.zeros(B, H, T, d)
        o_win = torch.zeros(B, H, T, d)
        for b in range(B):
            n_cmp = (T - L) // S + 1 if T >= L else 0  # blocks that fit in T tokens
            for t in range(T):
                visible = [i for i in range(n_cmp) if i * S + L - 1 <= t]
                # compressed branch + p_cmp per head
                p_heads = []
                for h in range(H):
                    g = h // G
                    if visible:
                        keys = torch.stack(
                            [_phi(mixer, "k", k_cmp[b, g, i * S : i * S + L]) for i in visible]
                        )
                        vals = torch.stack(
                            [_phi(mixer, "v", v_cmp[b, g, i * S : i * S + L]) for i in visible]
                        )
                        p = torch.softmax(keys @ q[b, h, t] / math.sqrt(d), dim=0)
                        o_cmp[b, h, t] = p @ vals
                    else:
                        p = torch.zeros(0)
                    p_heads.append(p)
                # block scores: sum p_cmp over compressed blocks sharing at least one token
                n_blocks = math.ceil(T / Lp)
                p_slc = torch.zeros(H, n_blocks)
                for h in range(H):
                    for pos_in_visible, i in enumerate(visible):
                        tokens = set(range(i * S, i * S + L))
                        for j in range(n_blocks):
                            if tokens & set(range(j * Lp, (j + 1) * Lp)):
                                p_slc[h, j] += p_heads[h][pos_in_visible]
                for g in range(Hkv):
                    score = p_slc[g * G : (g + 1) * G].sum(0)
                    eligible = [j for j in range(n_blocks) if j * Lp <= t]
                    forced = {0, t // Lp} | ({(t - Lp) // Lp} if t >= Lp else set())
                    ranked = sorted(
                        eligible,
                        key=lambda j: (0, j, 0.0) if j in forced else (1, -float(score[j]), j),
                    )
                    chosen = ranked[:n]
                    if override is not None:
                        chosen = [j for j in eligible if override(t, j)]
                    read = [s for s in range(t + 1) if s // Lp in chosen]
                    for h in range(g * G, (g + 1) * G):
                        p = torch.softmax(
                            torch.stack([k_slc[b, g, s] @ q[b, h, t] for s in read]) / math.sqrt(d),
                            dim=0,
                        )
                        o_slc[b, h, t] = sum(
                            a * v_slc[b, g, s] for a, s in zip(p, read, strict=True)
                        )
                for h in range(H):
                    g = h // G
                    recent = list(range(max(0, t - w + 1), t + 1))
                    p = torch.softmax(
                        torch.stack([k_win[b, g, s] @ q[b, h, t] for s in recent]) / math.sqrt(d),
                        dim=0,
                    )
                    o_win[b, h, t] = sum(a * v_win[b, g, s] for a, s in zip(p, recent, strict=True))
        mixed = (
            gates[..., 0].transpose(1, 2)[..., None] * o_cmp
            + gates[..., 1].transpose(1, 2)[..., None] * o_slc
            + gates[..., 2].transpose(1, 2)[..., None] * o_win
        )
        y = mixer.W_o(mixed.transpose(1, 2).reshape(B, T, -1))
    return o_cmp, o_slc, o_win, y


@pytest.mark.parametrize(
    ("T", "kwargs"),
    [
        (13, {}),  # the contract setting: T crosses stride 2, block 4 and window 4 boundaries
        (7, {}),
        (25, {"n_select": 5, "window": 5}),  # free top-n slots beyond the forced blocks
        (21, {"select_block": 6, "n_select": 3}),  # l' = 6 is not a multiple of l = 4
    ],
)
def test_nsa_odd_length_matches_dense(make_mixer: MakeMixer, T: int, kwargs: dict):
    """Review Focus 1: odd lengths and unaligned blocks equal the loop-written reference."""
    mixer = _nsa(make_mixer("nsa", **kwargs))
    x = _x(T)
    parts = _branches(mixer, x)
    o_cmp, o_slc, o_win, y = _naive_nsa(mixer, x)
    torch.testing.assert_close(parts.cmp, o_cmp, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(parts.slc, o_slc, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(parts.win, o_win, atol=1e-5, rtol=1e-4)
    with torch.no_grad():
        got, _ = mixer(x, torch.arange(T))
    torch.testing.assert_close(got, y, atol=1e-5, rtol=1e-4)


def test_fixed_selection_equals_dense_masked(make_mixer: MakeMixer):
    """Each branch against a dense masked softmax written in the test, gates applied (#8)."""
    mixer = _nsa(make_mixer("nsa"))
    T = 13
    x = _x(T)
    n_blocks = math.ceil(T / mixer.select_block)
    fixed = torch.zeros(T, n_blocks, dtype=torch.bool)
    fixed[:, ::2] = True  # every query reads the even selection blocks, whatever the scores
    mixer.selection_override = fixed
    parts = _branches(mixer, x)

    o_cmp, o_slc, _, y = _naive_nsa(mixer, x, override=lambda t, j: j % 2 == 0)
    torch.testing.assert_close(parts.slc, o_slc, atol=1e-5, rtol=1e-4)

    # Dense masked version of the selected branch: a [T, T] mask over every token.
    B, H, d = 2, mixer.cfg.n_heads, mixer.cfg.head_dim
    G = H // mixer.n_kv_heads
    pos = torch.arange(T)
    with torch.no_grad():
        q = mixer.pos.rotate(mixer.W_q(x).view(B, T, H, d).transpose(1, 2), pos)
        k = mixer.pos.rotate(
            mixer.W_k_slc(x).view(B, T, mixer.n_kv_heads, d).transpose(1, 2), pos
        ).repeat_interleave(G, 1)
        v = mixer.W_v_slc(x).view(B, T, mixer.n_kv_heads, d).transpose(1, 2).repeat_interleave(G, 1)
    allowed = (pos[None, :] <= pos[:, None]) & ((pos[None, :] // mixer.select_block) % 2 == 0)
    scores = (q @ k.transpose(-1, -2)) / math.sqrt(d)
    dense = torch.softmax(scores.masked_fill(~allowed, -1e30), dim=-1) @ v
    torch.testing.assert_close(parts.slc, dense, atol=1e-5, rtol=1e-4)

    # Window branch: dense mask t - w < j <= t.
    with torch.no_grad():
        kw = mixer.pos.rotate(
            mixer.W_k_win(x).view(B, T, mixer.n_kv_heads, d).transpose(1, 2), pos
        ).repeat_interleave(G, 1)
        vw = (
            mixer.W_v_win(x).view(B, T, mixer.n_kv_heads, d).transpose(1, 2).repeat_interleave(G, 1)
        )
    near = (pos[None, :] <= pos[:, None]) & (pos[:, None] - pos[None, :] < mixer.window)
    dense_win = (
        torch.softmax(((q @ kw.transpose(-1, -2)) / math.sqrt(d)).masked_fill(~near, -1e30), -1)
        @ vw
    )
    torch.testing.assert_close(parts.win, dense_win, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(parts.cmp, o_cmp, atol=1e-5, rtol=1e-4)

    # Gates applied: y is W_o of the gate-weighted sum of the three branches.
    g = parts.gates
    mixed = g[..., 0:1] * parts.cmp + g[..., 1:2] * parts.slc + g[..., 2:3] * parts.win
    with torch.no_grad():
        expected = mixer.W_o(mixed.transpose(1, 2).reshape(B, T, -1))
        got, _ = mixer(x, pos)
    torch.testing.assert_close(got, expected, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(got, y, atol=1e-5, rtol=1e-4)


# --- selection rules --------------------------------------------------------------------------


def test_forced_blocks_always_selected(make_mixer: MakeMixer):
    mixer = _nsa(make_mixer("nsa", n_select=4))
    T = 33
    parts = _branches(mixer, _x(T))
    sel = parts.selected  # [B, H_kv, T, n_blocks]
    Lp = mixer.select_block
    for t in range(T):
        forced = {0, t // Lp} | ({(t - Lp) // Lp} if t >= Lp else set())
        assert sel[..., t, :].sum(-1).eq(min(4, t // Lp + 1)).all()
        for j in forced:
            assert sel[..., t, j].all(), f"block {j} not selected for query {t}"
        later = torch.arange(sel.shape[-1]) * Lp > t
        assert not sel[..., t, later].any()


def test_nsa_selection_shared_within_group(make_mixer: MakeMixer):
    """Review Focus 5: one block set per KV group, chosen from the group-summed scores."""
    mixer = _nsa(make_mixer("nsa", n_select=5))
    T = 33
    x = _x(T)
    parts = _branches(mixer, x)
    B, H, Hkv = 2, mixer.cfg.n_heads, mixer.n_kv_heads
    G = H // Hkv
    assert Hkv < H
    n_blocks = parts.selected.shape[-1]
    assert parts.selected.shape == (B, Hkv, T, n_blocks)  # no head axis: shared by the group

    p_slc = selection_scores(
        parts.p_cmp,
        compress_block=mixer.compress_block,
        compress_stride=mixer.compress_stride,
        select_block=mixer.select_block,
        n_select_blocks=n_blocks,
    )  # [B, H, T, n_blocks], per query head
    Lp = mixer.select_block

    def top_n(score: torch.Tensor, t: int) -> set[int]:
        eligible = [j for j in range(n_blocks) if j * Lp <= t]
        forced = {0, t // Lp} | ({(t - Lp) // Lp} if t >= Lp else set())
        ranked = sorted(
            eligible, key=lambda j: (0, j, 0.0) if j in forced else (1, -float(score[j]), j)
        )
        return set(ranked[: mixer.n_select])

    differs = 0
    for b in range(B):
        for g in range(Hkv):
            for t in range(T):
                grouped = p_slc[b, g * G : (g + 1) * G, t].sum(0)
                chosen = {j for j in range(n_blocks) if bool(parts.selected[b, g, t, j])}
                assert chosen == top_n(grouped, t)
                for h in range(g * G, (g + 1) * G):  # a head alone would often choose differently
                    differs += int(top_n(p_slc[b, h, t], t) != chosen)
    assert differs > 0, "test data never separates per-head from group selection"


def test_nsa_early_queries_finite(make_mixer: MakeMixer):
    """Queries before the first complete compressed block (t < l - 1) get no compressed read."""
    mixer = _nsa(make_mixer("nsa"))
    L = mixer.compress_block
    x = _x(L - 1)  # every query is early
    parts = _branches(mixer, x)
    assert torch.equal(parts.cmp, torch.zeros_like(parts.cmp))
    assert parts.p_cmp.shape[-1] == 0
    with torch.no_grad():
        y, _ = mixer(x, torch.arange(L - 1))
    assert bool(torch.isfinite(y).all())

    longer = _branches(mixer, _x(13))
    assert bool(torch.isfinite(longer.slc).all()) and bool(torch.isfinite(longer.win).all())
    assert torch.equal(longer.cmp[:, :, : L - 1], torch.zeros_like(longer.cmp[:, :, : L - 1]))
    assert longer.cmp[:, :, L - 1 :].abs().sum() > 0  # the first block becomes visible at t = l-1


# --- construction -----------------------------------------------------------------------------


def _build(cfg: MixerConfig, **kwargs):
    from attnlab.attention.registry import build_mixer

    pos = NoPE(d_model=cfg.d_model, n_heads=cfg.n_heads, head_dim=cfg.head_dim, max_seq_len=64)
    return build_mixer("nsa", cfg, pos, 0, **kwargs)


def test_nsa_rejects_nondividing_blocks(tiny_mixer_cfg: MixerConfig):
    with pytest.raises(ValueError, match="compress_stride"):
        _build(tiny_mixer_cfg, compress_block=4, compress_stride=3, select_block=6)
    with pytest.raises(ValueError, match="compress_stride"):
        _build(tiny_mixer_cfg, compress_block=4, compress_stride=2, select_block=5)


def test_nsa_rejects_nondividing_heads():
    cfg = MixerConfig(d_model=32, n_heads=4, n_kv_heads=3, head_dim=8, n_layers=2, max_seq_len=64)
    with pytest.raises(ValueError, match="n_kv_heads"):
        _build(cfg, compress_block=4, compress_stride=2, select_block=4)


@pytest.mark.parametrize(
    "kwargs", [{"n_select": 0}, {"window": 0}, {"compress_stride": 0}, {"compress_block": 0}]
)
def test_nsa_rejects_non_positive_sizes(tiny_mixer_cfg: MixerConfig, kwargs: dict):
    with pytest.raises(ValueError, match="at least 1"):
        _build(tiny_mixer_cfg, **{"compress_block": 4, "compress_stride": 2, **kwargs})
