"""Tests for DeepSeek-V4 compressed sparse attention (reduced reference).

The reference checks (``_naive_*``) are written as plain loops over batch, head, query, entry
and channel from the paper's equations (9-19 and 27); they use the mixer's weights but none of
its gather, masking or selection code. Everything runs in float64 so the comparisons are tight.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import pytest
import torch

from attnlab.attention.base import Mixer, MixerConfig
from attnlab.attention.cache import CompositeCache, KVCache, RingKVCache
from attnlab.attention.csa import CSA, Compressor
from attnlab.attention.registry import build_mixer
from attnlab.positional.base import NoPE

pytestmark = pytest.mark.unit

MakeMixer = Callable[..., Mixer]
ATOL = 1e-9


def _csa(mixer: Mixer) -> CSA:
    """A float64 CSA whose zero-initialised parameters are given values, so tests use them."""
    assert isinstance(mixer, CSA)
    gen = torch.Generator().manual_seed(11)
    with torch.no_grad():
        for comp in (mixer.kv_comp, mixer.idx_comp):
            comp.B_a.copy_(torch.randn(comp.B_a.shape, generator=gen))
            comp.B_b.copy_(torch.randn(comp.B_b.shape, generator=gen))
        mixer.sink_logit.copy_(torch.randn(mixer.sink_logit.shape, generator=gen))
        for norm in (mixer.q_norm, mixer.kv_norm):
            norm.weight.copy_(1 + 0.3 * torch.randn(norm.weight.shape, generator=gen))
    return mixer.double()


def _x(t: int, batch: int = 2, seed: int = 3) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(batch, t, 32, generator=gen).double()


# --- naive references from the paper's equations ----------------------------------------------


def _naive_compress(comp: Compressor, x: torch.Tensor) -> torch.Tensor:
    """Eqs. 9-12 for one sequence ``x [T, d]``: ``[T // m, width]``, entry by entry, channel by
    channel."""
    m = comp.m
    ca, cb = x @ comp.W_aKV.weight.T, x @ comp.W_bKV.weight.T
    za, zb = x @ comp.W_aZ.weight.T, x @ comp.W_bZ.weight.T
    out = torch.zeros(x.shape[0] // m, ca.shape[1], dtype=x.dtype)
    for i in range(x.shape[0] // m):
        for ch in range(ca.shape[1]):
            logits = [za[m * i + j, ch] + comp.B_a[j, ch] for j in range(m)]
            values = [ca[m * i + j, ch] for j in range(m)]
            if i > 0:  # stream b of entry 0 is padded with -inf logits and zero values
                logits += [zb[m * (i - 1) + j, ch] + comp.B_b[j, ch] for j in range(m)]
                values += [cb[m * (i - 1) + j, ch] for j in range(m)]
            s = torch.softmax(torch.stack(logits), dim=0)
            out[i, ch] = (s * torch.stack(values)).sum()
    return out


def _rope_tail(mixer: CSA, t: torch.Tensor, positions: torch.Tensor, inverse: bool = False):
    """Partial RoPE on the last ``rope_dim`` dims of ``t [..., T, c]``."""
    r = mixer.rope_dim
    tail = mixer.pos.rotate(t[..., -r:], positions, inverse=inverse)
    return torch.cat([t[..., :-r], tail], dim=-1)


def _naive_entries(mixer: CSA, x: torch.Tensor) -> list[torch.Tensor]:
    """Per batch element: normalised, rotated compressed entries ``[n_entries, c]``."""
    m = mixer.m
    out = []
    for b in range(x.shape[0]):
        ent = mixer.kv_norm(_naive_compress(mixer.kv_comp, x[b]))
        pos = m * (torch.arange(ent.shape[0]) + 1) - 1
        out.append(_rope_tail(mixer, ent[None, None], pos)[0, 0])
    return out


def _naive_scores(mixer: CSA, x: torch.Tensor) -> torch.Tensor:
    """Eqs. 13-16 for every (token, entry) pair, ``[B, T, n_entries]``, no mask."""
    B, T, _ = x.shape
    HI, cI = mixer.indexer_heads, mixer.indexer_dim
    q = mixer.W_IUQ(mixer.W_DQ(x)).view(B, T, HI, cI)
    w = mixer.W_w(x)
    scores = torch.zeros(B, T, T // mixer.m, dtype=x.dtype)
    for b in range(B):
        k = _naive_compress(mixer.idx_comp, x[b])
        for t in range(T):
            for s in range(k.shape[0]):
                for h in range(HI):
                    scores[b, t, s] += w[b, t, h] * torch.relu(q[b, t, h] @ k[s])
    return scores


def _topk_selection(mixer: CSA, x: torch.Tensor) -> torch.Tensor:
    """Bool ``[B, T, n_entries]``: the ``top_k`` best-scored visible entries of each token."""
    with torch.no_grad():
        scores = _naive_scores(mixer, x)
    B, T, n = scores.shape
    chosen = torch.zeros(B, T, n, dtype=torch.bool)
    for b in range(B):
        for t in range(T):
            visible = [i for i in range(n) if mixer.m * (i + 1) <= t]
            ranked = sorted(visible, key=lambda i: -float(scores[b, t, i]))
            for i in ranked[: mixer.top_k]:
                chosen[b, t, i] = True
    return chosen


def _naive_csa(mixer: CSA, x: torch.Tensor, selected: torch.Tensor | None = None):
    """Pre-``W_o`` output ``o [B, H, T, c]``, ``y`` and the attention mass ``p [B, T, n_ent]``
    that heads put on compressed entries, from eqs. 18, 19, 27 and the p. 12-13 extras.

    ``selected`` (bool ``[B, T, n_entries]``) fixes the compressed entries each token reads;
    ``None`` reads every visible one.
    """
    B, T, _ = x.shape
    H, c, m, w = mixer.cfg.n_heads, mixer.cfg.head_dim, mixer.m, mixer.window
    positions = torch.arange(T)
    with torch.no_grad():
        q = mixer.W_UQ(mixer.W_DQ(x)).view(B, T, H, c).transpose(1, 2)
        q = _rope_tail(mixer, mixer.q_norm(q), positions)
        raw = _rope_tail(mixer, mixer.kv_norm(mixer.W_KV(x))[:, None], positions)[:, 0]
        ents = _naive_entries(mixer, x)
        o = torch.zeros(B, H, T, c, dtype=x.dtype)
        mass = torch.zeros(B, T, T // m, dtype=x.dtype)
        for b in range(B):
            for t in range(T):
                visible = [i for i in range(len(ents[b])) if m * (i + 1) <= t]
                if selected is not None:
                    visible = [i for i in visible if selected[b, t, i]]
                recent = list(range(max(0, t - w + 1), t + 1))
                keys = torch.stack([ents[b][i] for i in visible] + [raw[b, s] for s in recent])
                for h in range(H):
                    logits = keys @ q[b, h, t] / math.sqrt(c)
                    e = torch.exp(logits)
                    a = e / (e.sum() + torch.exp(mixer.sink_logit[h]))  # eq. 27
                    o[b, h, t] = a @ keys
                    for pos_in_set, i in enumerate(visible):
                        mass[b, t, i] += a[pos_in_set]
        # the inverse rotation at each query's own position (p. 13), one token at a time
        for t in range(T):
            o[:, :, t : t + 1] = _rope_tail(mixer, o[:, :, t : t + 1], positions[t : t + 1], True)
        y = mixer.W_o(o.transpose(1, 2).reshape(B, T, -1))
    return o, y, mass


# --- the compressor (eqs. 9-12) -----------------------------------------------------------------


@pytest.mark.parametrize("m", [4, 3, 1])
def test_compressor_matches_eq_11_12(make_mixer: MakeMixer, m: int):
    mixer = _csa(make_mixer("csa", compress_ratio=m))
    x = _x(13)[0]
    with torch.no_grad():
        for comp in (mixer.kv_comp, mixer.idx_comp):
            got = comp(x[None])[0]
            assert got.shape == (13 // m, comp.width)
            torch.testing.assert_close(got, _naive_compress(comp, x), atol=ATOL, rtol=0)


def test_first_entry_ignores_stream_b(make_mixer: MakeMixer):
    mixer = _csa(make_mixer("csa"))
    comp, m = mixer.kv_comp, mixer.m
    x = _x(8)[0]
    with torch.no_grad():
        # Entry 0 is a softmax over the m stream-a rows alone.
        za = x[:m] @ comp.W_aZ.weight.T + comp.B_a
        s = torch.softmax(za, dim=0)
        expected = (s * (x[:m] @ comp.W_aKV.weight.T)).sum(0)
        before = comp(x[None])[0]
        torch.testing.assert_close(before[0], expected, atol=ATOL, rtol=0)
        # Rewriting every stream-b parameter leaves entry 0 alone and moves entry 1.
        comp.W_bKV.weight.add_(1.0)
        comp.W_bZ.weight.add_(1.0)
        comp.B_b.add_(1.0)
        after = comp(x[None])[0]
    torch.testing.assert_close(after[0], before[0], atol=ATOL, rtol=0)
    assert (after[1] - before[1]).abs().max() > 1e-3


def test_compressor_cached_chunks_equal_full():
    """Entries computed from a held buffer plus a new chunk equal those of the full sequence."""
    comp = Compressor(d_model=32, width=8, m=4).double()
    x = _x(23)
    with torch.no_grad():
        full = comp(x)
        # Hold the last 2m - 1 rows before a chunk of 9 tokens, as the cache does at length 14.
        start = 14 - 7
        part = comp(x[:, start:21], start=start, first=14 // 4)
    torch.testing.assert_close(part, full[:, 14 // 4 : 21 // 4], atol=ATOL, rtol=0)


# --- attention against dense computations -------------------------------------------------------


def test_entry_visibility_is_causal(make_mixer: MakeMixer):
    """Eq. 16: entry i is read from token m(i + 1) on, not a token earlier.

    With a one-token window the first token of block 1 (token 4) reaches the output of tokens
    5, 6 and 7 only through entry 1, which is not readable yet (token 7 completes it, token 8
    is the first to read it).
    """
    mixer = _csa(make_mixer("csa", window=1, top_k=3))
    x = _x(10)
    perturbed = x.clone()
    perturbed[:, 4] += torch.randn_like(perturbed[:, 4])
    with torch.no_grad():
        y, _ = mixer(x, torch.arange(10))
        y2, _ = mixer(perturbed, torch.arange(10))
    torch.testing.assert_close(y2[:, :4], y[:, :4], atol=1e-12, rtol=0)
    torch.testing.assert_close(y2[:, 5:8], y[:, 5:8], atol=1e-12, rtol=0)
    assert (y2[:, 8] - y[:, 8]).abs().max() > 1e-4  # entry 1 became visible


def test_fixed_selection_equals_dense_masked(make_mixer: MakeMixer):
    """(#8) Read a fixed set of entries: one softmax over entries and window plus the sink."""
    mixer = _csa(make_mixer("csa"))
    T = 13
    x = _x(T)
    gen = torch.Generator().manual_seed(5)
    fixed = torch.rand(2, T, T // mixer.m, generator=gen) < 0.5
    mixer.selection_override = fixed
    _, y_ref, _ = _naive_csa(mixer, x, fixed)
    with torch.no_grad():
        y, _ = mixer(x, torch.arange(T))
    torch.testing.assert_close(y, y_ref, atol=ATOL, rtol=0)


def test_inverse_rope_on_output(make_mixer: MakeMixer):
    mixer = _csa(make_mixer("csa", top_k=3))  # every visible entry is read
    T = 13
    x = _x(T)
    r = torch.randn(2, 4, T, mixer.cfg.head_dim, dtype=torch.float64)
    positions = torch.arange(T)
    back = mixer.pos.rotate(mixer.pos.rotate(r, positions), positions, inverse=True)
    torch.testing.assert_close(back, r, atol=ATOL, rtol=0)

    captured: list[torch.Tensor] = []
    handle = mixer.W_o.register_forward_hook(lambda _m, args, _out: captured.append(args[0]))
    with torch.no_grad():
        mixer(x, positions)
    handle.remove()
    o_ref, _, _ = _naive_csa(mixer, x)  # applies the inverse rotation at the query position
    torch.testing.assert_close(
        captured[0], o_ref.transpose(1, 2).reshape(2, T, -1), atol=ATOL, rtol=0
    )
    # The rotation is not a no-op: without it the output differs.
    o_plain = _naive_csa_without_inverse(mixer, x)
    assert (o_plain - o_ref).abs().max() > 1e-3


def _naive_csa_without_inverse(mixer: CSA, x: torch.Tensor) -> torch.Tensor:
    saved = mixer.pos.rotate
    calls = {"n": 0}

    def rotate(t, positions, *, inverse=False):
        calls["n"] += 1
        return t if inverse else saved(t, positions)

    mixer.pos.rotate = rotate  # type: ignore[method-assign]
    try:
        o, _, _ = _naive_csa(mixer, x)
    finally:
        del mixer.pos.rotate
    return o


def test_index_scores_match_eq_13_16(make_mixer: MakeMixer):
    mixer = _csa(make_mixer("csa"))
    x = _x(13)
    with torch.no_grad():
        got = mixer.index_scores(x, torch.arange(13))
    torch.testing.assert_close(got, _naive_scores(mixer, x), atol=ATOL, rtol=0)


@pytest.mark.parametrize(
    ("T", "kwargs"),
    [
        (13, {}),  # the contract setting: T = 13 is not a multiple of m = 4 or window 4
        (22, {"compress_ratio": 3, "window": 5}),  # 7 entries, top-2 selection is binding
        (9, {"top_k": 1}),
    ],
)
def test_default_selection_is_topk_of_eq_17(make_mixer: MakeMixer, T: int, kwargs: dict):
    mixer = _csa(make_mixer("csa", **kwargs))
    x = _x(T)
    selected = _topk_selection(mixer, x)
    _, y_ref, _ = _naive_csa(mixer, x, selected)
    with torch.no_grad():
        y, _ = mixer(x, torch.arange(T))
    torch.testing.assert_close(y, y_ref, atol=ATOL, rtol=0)


@pytest.mark.parametrize(
    ("T", "kwargs"),
    [(13, {"top_k": 3}), (7, {"top_k": 8}), (25, {"compress_ratio": 3, "top_k": 8, "window": 5})],
)
def test_csa_odd_length_matches_dense(make_mixer: MakeMixer, T: int, kwargs: dict):
    """Review Focus 1: T not a multiple of m or the window; top_k covers every visible entry,
    so the restriction is vacuous and the result is the dense softmax over entries and window."""
    mixer = _csa(make_mixer("csa", **kwargs))
    x = _x(T)
    _, y_ref, _ = _naive_csa(mixer, x)
    with torch.no_grad():
        y, _ = mixer(x, torch.arange(T))
    torch.testing.assert_close(y, y_ref, atol=ATOL, rtol=0)


@pytest.mark.parametrize("T", [1, 2, 3, 4])
def test_csa_before_first_block_finite(make_mixer: MakeMixer, T: int):
    """Review Focus 2: with t < m no entry is readable (eq. 16); only the window and the sink."""
    mixer = _csa(make_mixer("csa"))
    assert mixer.m >= T
    x = _x(T)
    with torch.no_grad():
        y, _ = mixer(x, torch.arange(T))
    assert bool(torch.isfinite(y).all())
    _, y_ref, _ = _naive_csa(mixer, x)
    torch.testing.assert_close(y, y_ref, atol=ATOL, rtol=0)

    mixer.train()
    y, _ = mixer(x, torch.arange(T))
    (y.sum() + (mixer.aux_loss if mixer.aux_loss is not None else 0)).backward()
    for name, p in mixer.named_parameters():
        assert p.grad is None or bool(torch.isfinite(p.grad).all()), name


# --- the indexer's training signal ---------------------------------------------------------------


def test_csa_indexer_gets_grad_from_aux_loss(make_mixer: MakeMixer):
    mixer = _csa(make_mixer("csa")).train()
    x = _x(13)
    mixer(x, torch.arange(13))
    assert mixer.aux_loss is not None
    mixer.aux_loss.backward()
    indexer = ("W_IUQ", "W_w", "idx_comp.")
    for name, p in mixer.named_parameters():
        if name.startswith(indexer):
            assert p.grad is not None and p.grad.abs().sum() > 0, f"{name}: no gradient"
        else:
            assert p.grad is None, f"{name} received a gradient from the indexer loss"


def test_aux_loss_is_kl_over_selected_entries(make_mixer: MakeMixer):
    mixer = _csa(make_mixer("csa", indexer_loss_weight=0.5)).train()
    T = 13
    x = _x(T)
    with torch.no_grad():
        scores = _naive_scores(mixer, x)
    selected = _topk_selection(mixer, x)
    _, _, mass = _naive_csa(mixer, x, selected)
    kl = torch.zeros(2, T, dtype=x.dtype)
    for b in range(2):
        for t in range(T):
            idx = [i for i in range(scores.shape[-1]) if selected[b, t, i]]
            if not idx:
                continue
            p = mass[b, t, idx] / mass[b, t, idx].sum()
            logq = torch.log_softmax(scores[b, t, idx], dim=0)
            kl[b, t] = (p * (p.log() - logq)).sum()
    mixer(x, torch.arange(T))
    assert mixer.aux_loss is not None
    torch.testing.assert_close(mixer.aux_loss, 0.5 * kl.mean(), atol=1e-9, rtol=0)


def test_aux_loss_only_in_training_and_reset(make_mixer: MakeMixer):
    mixer = _csa(make_mixer("csa"))
    x = _x(13)
    mixer.train()
    mixer(x, torch.arange(13))
    assert mixer.aux_loss is not None
    mixer.eval()
    mixer(x, torch.arange(13))
    assert mixer.aux_loss is None
    mixer.train()
    with torch.no_grad():
        mixer(x, torch.arange(13))
    assert mixer.aux_loss is None


# --- the cache -----------------------------------------------------------------------------------


@pytest.mark.parametrize("chunks", [(13,), (6, 7), (1, 12), (9, 4), (4, 4, 5), (2, 2, 9)])
@pytest.mark.parametrize("m", [4, 3])
def test_chunked_prefill_matches_full(make_mixer: MakeMixer, chunks: tuple[int, ...], m: int):
    """Chunks of any size, then one-token steps, give the full-sequence output."""
    mixer = _csa(make_mixer("csa", compress_ratio=m))
    T = 13
    x = _x(T)
    with torch.no_grad():
        full, _ = mixer(x, torch.arange(T))
        cache = mixer.init_cache(2, torch.device("cpu"), torch.float64)
        outs, start = [], 0
        for n in chunks:
            y, cache = mixer(x[:, start : start + n], torch.arange(start, start + n), cache)
            outs.append(y)
            start += n
    torch.testing.assert_close(torch.cat(outs, dim=1), full, atol=ATOL, rtol=0)


def test_cache_layout_and_bytes(make_mixer: MakeMixer):
    mixer = _csa(make_mixer("csa"))
    x = _x(13)
    cache = mixer.init_cache(2, torch.device("cpu"), torch.float64)
    with torch.no_grad():
        for t in range(13):
            _, cache = mixer(x[:, t : t + 1], torch.tensor([t]), cache)
    assert isinstance(cache, CompositeCache)
    assert set(cache.parts) == {"comp", "icomp", "win", "pending"}
    comp, icomp, win, pending = (cache.parts[k] for k in ("comp", "icomp", "win", "pending"))
    assert isinstance(comp, KVCache) and isinstance(icomp, KVCache)
    assert isinstance(win, RingKVCache) and isinstance(pending, KVCache)
    assert comp.k is not None and comp.k.shape == (2, 1, 3, mixer.cfg.head_dim)
    assert icomp.k is not None and icomp.k.shape == (2, 1, 3, mixer.indexer_dim)
    assert win.k is not None and win.k.shape == (2, 1, mixer.window, mixer.cfg.head_dim)
    assert pending.k is not None and pending.k.shape == (2, 2 * mixer.m - 1, 32)
    # (floor(T / m) * (c + c_I) + min(T, window) * c + min(T, 2m - 1) * d_model) * B * elsize
    expected = (3 * (8 + 8) + 4 * 8 + 7 * 32) * 2 * 8
    assert mixer.cache_bytes(13, torch.float64, batch=2) == expected
    assert cache.nbytes() == expected


def test_cache_tensors_own_their_storage(make_mixer: MakeMixer):
    """A cache holds no view of a larger buffer, so ``nbytes()`` is what is really kept."""
    mixer = _csa(make_mixer("csa"))
    x = _x(33)
    cache = mixer.init_cache(2, torch.device("cpu"), torch.float64)
    assert isinstance(cache, CompositeCache)

    def check() -> None:
        for name, part in cache.parts.items():
            assert isinstance(part, KVCache | RingKVCache)
            assert part.k is not None
            held = part.k.numel() * part.k.element_size()
            assert part.k.untyped_storage().nbytes() == held, f"{name} keeps a view"

    with torch.no_grad():
        mixer(x[:, :27], torch.arange(27), cache)  # a prefill longer than 2m - 1 and the window
        check()
        for t in range(27, 33):
            mixer(x[:, t : t + 1], torch.tensor([t]), cache)
            check()


# --- construction -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"compress_ratio": 0}, "compress_ratio"),
        ({"top_k": 0}, "top_k"),
        ({"window": 0}, "window"),
        ({"indexer_heads": 0}, "indexer_heads"),
        ({"indexer_dim": 0}, "indexer_dim"),
        ({"indexer_loss_weight": -1.0}, "indexer_loss_weight"),
    ],
)
def test_rejects_bad_arguments(make_mixer: MakeMixer, kwargs: dict, match: str):
    with pytest.raises(ValueError, match=match):
        make_mixer("csa", **kwargs)


def test_rejects_head_dim_too_small_for_rope():
    cfg = MixerConfig(d_model=4, n_heads=4, n_kv_heads=1, head_dim=1, n_layers=1, max_seq_len=8)
    pos = NoPE(d_model=4, n_heads=4, head_dim=1, max_seq_len=8)
    with pytest.raises(ValueError, match="head_dim"):
        build_mixer("csa", cfg, pos, 0)


def test_default_sizes_follow_the_reduced_recipe(make_mixer: MakeMixer):
    mixer = make_mixer("csa", **{})
    assert isinstance(mixer, CSA)
    c = mixer.cfg.head_dim
    assert mixer.rope_dim == 2 * max(1, c // 16)
    assert mixer.q_latent_dim == 2 * c
    default = build_mixer("csa", mixer.cfg, mixer.pos, 0)
    assert isinstance(default, CSA)
    assert (default.m, default.indexer_heads, default.indexer_dim) == (4, 4, 32)
    assert (default.top_k, default.window, default.indexer_loss_weight) == (16, 64, 1.0)
