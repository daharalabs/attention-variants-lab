"""The five per-family decode animations: one token arrives at a time, the picture shows what
that family keeps in memory, and the live tensor shapes are printed under it.

Every number on screen comes from :mod:`figures.decode` (real mixers and caches) or
:mod:`figures.patterns` (real gate and selection code); this module only draws them.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from . import decode, patterns
from .canvas import Canvas
from .gif import Frame
from .style import FAMILY_MARKER, Theme, mix

BASE_W, BASE_H = 800, 460
TOKENS = ["The", "cat", "sat", "on", "the", "mat", "because", "it", "was", "warm"]


@dataclass(frozen=True)
class FamilyConfig:
    """Output size and timing; ``steps`` is how many tokens arrive (small in the tests)."""

    width: int = BASE_W
    height: int = BASE_H
    step_ms: int = 650
    final_ms: int = 2800


def _fmt(n: int | float) -> str:
    return f"{int(n):,}"


def _header(c: Canvas, family: str, title: str, subtitle: str) -> None:
    th = c.theme
    c.marker(46, 28, FAMILY_MARKER[family], 14, th.family[family])
    c.text(62, 13, title, 19, th.ink, weight="bold")
    c.text(62, 42, subtitle, 11, th.muted)


def _token_strip(c: Canvas, upto: int, y: float = 74, x0: float = 40, width: float = 720) -> None:
    """The tokens of the toy sentence; ``upto`` have arrived, the last one is highlighted."""
    th = c.theme
    n = len(TOKENS)
    w = width / n
    for i, tok in enumerate(TOKENS):
        arrived = i < upto
        cur = i == upto - 1
        fill = th.family["softmax"] if cur else (th.panel if arrived else None)
        c.rect(
            x0 + i * w + 2, y, w - 4, 24, fill, edge=th.edge if not cur else None, lw=1, radius=4
        )
        c.text(
            x0 + i * w + w / 2,
            y + 12,
            tok,
            11,
            "#ffffff" if cur else (th.ink if arrived else mix(th.bg, th.muted, 0.45)),
            ha="center",
            va="center",
            weight="bold" if cur else "normal",
        )
    c.text(x0, y - 15, "tokens arriving", 9.5, th.muted)


def _mono(
    c: Canvas, x: float, y: float, s: str, color: str | None = None, size: float = 11
) -> None:
    c.text(x, y, s, size, color or c.theme.ink, mono=True)


def _ramp(theme: Theme, family: str, i: int, n: int) -> str:
    """The ``i``-th of ``n`` shades of the family colour, darkest first."""
    t = 1.0 - 0.62 * (i / max(1, n - 1))
    return mix(theme.bg, theme.family[family], t)


# --- softmax ---------------------------------------------------------------------------------


def softmax_frames(theme: Theme, cfg: FamilyConfig | None = None, steps: int = 10) -> list[Frame]:
    """MHA, GQA and MQA caches growing by one row per token."""
    cfg = cfg or FamilyConfig()
    names = [("mha", "MHA", 6), ("gqa", "GQA", 2), ("mqa", "MQA", 1)]
    traces = {n: decode.decode_kv(n, steps) for n, _, _ in names}
    full = traces["mha"][-1].nbytes
    frames: list[Frame] = []
    for t in range(1, steps + 1):
        c = Canvas(cfg.width, cfg.height, theme)
        _header(
            c,
            "softmax",
            "Softmax: the KV cache grows by one row per token",
            "30M-model shapes: 6 query heads, head size 64, bfloat16. GQA has 2 KV heads, MQA 1.",
        )
        _token_strip(c, t)
        col_w, x0, gap = 232, 40, 12
        for ci, (name, label, hkv) in enumerate(names):
            x = x0 + ci * (col_w + gap)
            tr = traces[name]
            c.text(x, 118, label, 15, theme.ink, weight="bold")
            c.text(x + 52, 122, f"H_kv = {hkv}", 11, theme.muted)
            # which KV head each of the 6 query heads reads
            c.text(x, 144, "q heads", 9.5, theme.muted)
            group = 6 // hkv
            for qh in range(6):
                c.rect(
                    x + 52 + qh * 15, 143, 12, 12, _ramp(theme, "softmax", qh // group, 6), radius=2
                )
            # column labels K | V
            cell, step = 13, 15
            rx = x + 22
            kw = hkv * step
            c.text(rx, 164, "K", 10, theme.muted, weight="bold")
            c.text(rx + kw + 8, 164, "V", 10, theme.muted, weight="bold")
            for row in range(t):
                ry = 180 + row * 15
                newest = row == t - 1
                c.text(x + 16, ry + 5.5, str(row + 1), 8.5, theme.muted, ha="right", va="center")
                for part in range(2):
                    for h in range(hkv):
                        cx = rx + part * (kw + 8) + h * step
                        c.rect(
                            cx,
                            ry,
                            cell,
                            cell - 1,
                            _ramp(theme, "softmax", h, 6),
                            edge=theme.ink if newest else None,
                            lw=1.2,
                        )
            step_info = tr[t - 1]
            _mono(c, x, 350, f"K,V: {list(step_info.k_shape)}".replace("'", ""), size=10)
            per = tr[0].nbytes
            _mono(c, x, 366, f"{t} x {_fmt(per)} = {_fmt(step_info.nbytes)} B", size=10)
            bw = (col_w - 8) * step_info.nbytes / full
            c.rect(x, 388, col_w - 8, 10, theme.faint, radius=2)
            c.rect(x, 388, max(2.0, bw), 10, theme.family["softmax"], radius=2)
            c.text(x, 403, f"{_fmt(per)} bytes per token", 11, theme.ink, weight="bold")
        c.text(
            40,
            432,
            "Each new token writes one K row and one V row per KV head, and every later query "
            "reads all of them.",
            10.5,
            theme.muted,
        )
        frames.append(Frame(c.to_image(), cfg.final_ms if t == steps else cfg.step_ms))
    return frames


# --- latent ----------------------------------------------------------------------------------


def latent_frames(theme: Theme, cfg: FamilyConfig | None = None, steps: int = 10) -> list[Frame]:
    """MHA versus MLA: one compressed latent plus a shared rotary key per token."""
    cfg = cfg or FamilyConfig()
    mha = decode.decode_kv("mha", steps)
    mla, d_c, d_r = decode.decode_mla(steps)
    per_mha, per_mla = mha[0].nbytes, mla[0].nbytes
    kv = decode.BASE.n_kv_heads
    del kv
    elems_mha = per_mha // decode.ELSIZE
    unit = 0.40  # pixels per cached number
    ctx = 8192
    at_ctx = (decode.bytes_per_token("mha", ctx), decode.bytes_per_token("mla", ctx))
    frames: list[Frame] = []
    for t in range(1, steps + 1):
        c = Canvas(cfg.width, cfg.height, theme)
        _header(
            c,
            "softmax",
            "Latent: cache one compressed vector per token",
            "MHA caches keys and values for 6 heads. MLA caches a latent plus one shared rotary "
            "key.",
        )
        _token_strip(c, t)
        blue = theme.family["softmax"]
        light = mix(theme.bg, blue, 0.45)
        # MHA column
        xa, xb = 40, 420
        c.text(xa, 118, "MHA", 15, theme.ink, weight="bold")
        c.text(xa + 52, 122, "K and V for 6 heads", 11, theme.muted)
        c.text(xb, 118, "MLA", 15, theme.ink, weight="bold")
        c.text(xb + 52, 122, "latent c_kv + shared rotary key", 11, theme.muted)
        kw = elems_mha / 2 * unit
        c.text(xa + 24, 150, f"K  ({elems_mha // 2})", 9.5, theme.muted)
        c.text(xa + 24 + kw + 4, 150, f"V  ({elems_mha // 2})", 9.5, theme.muted)
        c.text(xb + 24, 150, f"c_kv  ({d_c})", 9.5, theme.muted)
        c.text(xb + 24 + d_c * unit + 4, 150, f"k_rope ({d_r})", 9.5, theme.muted)
        for row in range(t):
            ry = 168 + row * 16
            newest = row == t - 1
            ed = theme.ink if newest else None
            c.text(xa + 18, ry + 6, str(row + 1), 8.5, theme.muted, ha="right", va="center")
            c.rect(xa + 24, ry, kw, 14, blue, edge=ed, lw=1.2)
            c.rect(xa + 24 + kw + 4, ry, kw, 14, light, edge=ed, lw=1.2)
            c.text(xb + 18, ry + 6, str(row + 1), 8.5, theme.muted, ha="right", va="center")
            c.rect(xb + 24, ry, d_c * unit, 14, blue, edge=ed, lw=1.2)
            c.rect(xb + 24 + d_c * unit + 4, ry, d_r * unit, 14, light, edge=ed, lw=1.2)
        sa, sb = mha[t - 1], mla[t - 1]
        _mono(c, xa, 346, f"K,V: [1, 6, {t}, 64] each", size=10)
        _mono(c, xa, 362, f"{t} x {_fmt(per_mha)} = {_fmt(sa.nbytes)} B", size=10)
        _mono(c, xb, 346, f"c_kv: {list(sb.c_shape)}  k_rope: {list(sb.r_shape)}", size=10)
        _mono(c, xb, 362, f"{t} x {_fmt(per_mla)} = {_fmt(sb.nbytes)} B", size=10)
        c.text(xa, 384, f"{_fmt(per_mha)} bytes per token", 12, theme.ink, weight="bold")
        c.text(
            xb,
            384,
            f"{_fmt(per_mla)} bytes per token  ({per_mha / per_mla:.1f}x smaller)",
            12,
            theme.ink,
            weight="bold",
        )
        c.text(
            xa,
            408,
            f"At {ctx:,} tokens, one layer: {at_ctx[0] / 1e6:.1f} MB (MHA) against "
            f"{at_ctx[1] / 1e6:.1f} MB (MLA).",
            10.5,
            theme.muted,
        )
        c.text(
            xa,
            430,
            "The saving is in the cache only: the per-head keys and values are rebuilt from the "
            "latent when needed.",
            10.5,
            theme.muted,
        )
        frames.append(Frame(c.to_image(), cfg.final_ms if t == steps else cfg.step_ms))
    return frames


# --- window ----------------------------------------------------------------------------------


def window_frames(
    theme: Theme, cfg: FamilyConfig | None = None, steps: int = 20, window: int = 8, n_sink: int = 4
) -> list[Frame]:
    """A sliding window's ring buffer wrapping, and StreamingLLM's pinned sinks beside it."""
    cfg = cfg or FamilyConfig()
    plain = decode.decode_ring(steps, window, 0)
    sunk = decode.decode_ring(steps, window, n_sink)
    per_tok = decode.bytes_per_token("gqa", 1)
    orange = theme.family["restricted"]
    frames: list[Frame] = []
    slot_w, slot_h, gap = 50, 52, 6
    for t in range(1, steps + 1):
        c = Canvas(cfg.width, cfg.height, theme)
        _header(
            c,
            "restricted",
            "Window: a ring buffer that wraps, sinks that stay",
            f"Window of {window} tokens, {n_sink} sinks for StreamingLLM. A token goes to slot "
            f"position mod {window}, counted after the sinks.",
        )
        _token_strip_numbers(c, t, steps)
        for ri, (title, trace, sinks) in enumerate(
            (("Sliding window", plain, 0), ("StreamingLLM: sinks + window", sunk, n_sink))
        ):
            y = 122 + ri * 158
            c.text(40, y - 6, title, 14, theme.ink, weight="bold", va="bottom")
            st = trace[t - 1]
            x = 40
            for k in range(sinks):  # pinned sinks
                held = st.sink[k] if k < len(st.sink) else -1
                _slot(
                    c,
                    x,
                    y + 20,
                    slot_w,
                    slot_h,
                    held,
                    theme,
                    orange,
                    pinned=True,
                    newest=(held == t - 1),
                )
                x += slot_w + gap
            if sinks:
                c.text(40, y + 20 + slot_h + 4, "sinks, pinned", 9.5, theme.muted)
                x += 10
            ring_x0 = x
            nxt = (
                st.length - len(st.sink)
            ) % window  # the ring counts from the first non-sink token
            for k in range(window):
                held = st.ring[k]
                _slot(
                    c,
                    x,
                    y + 20,
                    slot_w,
                    slot_h,
                    held,
                    theme,
                    orange,
                    pinned=False,
                    newest=(held == t - 1),
                )
                if k == nxt and t < steps:
                    c.marker(x + slot_w / 2, y + 12, "v", 9, theme.muted)
                x += slot_w + gap
            c.text(
                ring_x0,
                y + 20 + slot_h + 4,
                f"ring buffer, {window} slots (next write marked)",
                9.5,
                theme.muted,
            )
            held_n = len(st.sink) + sum(1 for v in st.ring if v >= 0)
            _mono(
                c,
                40,
                y + 20 + slot_h + 24,
                f"K,V: [1, 2, {held_n}, 64]   {_fmt(st.nbytes)} B held   (full cache: {t} tokens, "
                f"{_fmt(t * per_tok)} B)",
                size=10,
            )
        c.text(
            40,
            436,
            "Evicted tokens are overwritten in place. The cache stops growing at the window; sinks "
            "keep attention stable.",
            10.5,
            theme.muted,
        )
        frames.append(Frame(c.to_image(), cfg.final_ms if t == steps else cfg.step_ms // 2))
    return frames


def _token_strip_numbers(c: Canvas, upto: int, total: int) -> None:
    """A thin progress bar of token numbers for the longer sequences."""
    th = c.theme
    w = 720 / total
    c.text(40, 59, "tokens arriving", 9.5, th.muted)
    for i in range(total):
        arrived = i < upto
        cur = i == upto - 1
        c.rect(
            40 + i * w + 1,
            74,
            w - 2,
            20,
            th.family["restricted"] if cur else (th.panel if arrived else None),
            edge=None if cur else th.edge,
            lw=1,
            radius=3,
        )
        c.text(
            40 + i * w + w / 2,
            84,
            str(i + 1),
            8.5,
            "#ffffff" if cur else (th.ink if arrived else mix(th.bg, th.muted, 0.5)),
            ha="center",
            va="center",
            weight="bold" if cur else "normal",
        )


def _slot(
    c: Canvas,
    x: float,
    y: float,
    w: float,
    h: float,
    held: int,
    th: Theme,
    color: str,
    *,
    pinned: bool,
    newest: bool,
) -> None:
    if held < 0:
        c.rect(x, y, w, h, None, edge=th.edge, lw=1, radius=4)
        return
    fill = (
        color
        if newest
        else mix(th.bg, color, 0.80 if pinned else (0.55 if th.name == "dark" else 0.38))
    )
    c.rect(x, y, w, h, fill, edge=th.ink if newest else None, lw=1.4, radius=4)
    c.text(
        x + w / 2,
        y + h / 2,
        f"t{held + 1}",
        12,
        "#ffffff" if (newest or pinned) else th.ink,
        ha="center",
        va="center",
        weight="bold",
    )


# --- state -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Stage:
    """One frame of the state animation: which state to show and what to say about it."""

    idx: int  # index into the state trace
    event: str
    message: str
    pre_write: bool = False  # the new token is arriving but is not written yet
    query: bool = False


_STAGES = (
    _Stage(0, "(nothing yet)", "Both start from an empty state."),
    _Stage(1, "token 1: key A, value [40, 7, 0]", "Key A is stored with value 40 in channel 0."),
    _Stage(
        2,
        "token 2: key B, value [0, 20, 33]",
        "Key B uses another row. The rows do not interfere.",
    ),
    _Stage(
        2,
        "token 3: key A again, value [55, 0, 12]",
        "Key A comes back with a new value. The delta rule first reads what it already holds.",
        pre_write=True,
    ),
    _Stage(
        3,
        "token 3: key A again, value [55, 0, 12]",
        "Additive: 40 + 55 = 95 piles up. Delta rule: the old 40 is replaced, so row A holds 55.",
    ),
    _Stage(
        4,
        "query: read key A",
        "Reading A returns 95 from the additive state and 55 from the delta rule (the latest).",
        query=True,
    ),
)


def state_frames(theme: Theme, cfg: FamilyConfig | None = None) -> list[Frame]:
    """A fixed state matrix: additive linear attention piles up, the delta rule overwrites."""
    cfg = cfg or FamilyConfig()
    tr = decode.state_trace()
    green = theme.family["state"]
    s1, s_long, dkdv = decode.state_bytes()
    frames: list[Frame] = []
    for si, stage in enumerate(_STAGES):
        c = Canvas(cfg.width, cfg.height, theme)
        _header(
            c,
            "state",
            "State: a fixed matrix, updated in place",
            "A d_k x d_v state per head. Additive attention adds; the delta rule overwrites.",
        )
        c.text(40, 70, "arriving:", 10, theme.muted)
        c.text(104, 68, stage.event, 13, theme.ink, weight="bold")
        for ci, (name, states, rule) in enumerate(
            (
                ("Additive linear attention", tr.additive, "S = S + k v^T"),
                ("Delta rule", tr.delta, "S = S + k (v - S^T k)^T"),
            )
        ):
            x = 40 + ci * 390
            c.text(x, 110, name, 14, theme.ink, weight="bold")
            c.text(x, 130, rule, 10.5, theme.muted, mono=True)
            S = states[stage.idx]
            _state_tile(
                c,
                x + 40,
                160,
                S,
                theme,
                green,
                highlight_row=0 if stage.idx >= 3 or stage.pre_write else None,
            )
            c.text(
                x + 40,
                160 + 4 * 34 + 6,
                "rows: key directions A, B, ...    columns: value channels",
                9,
                theme.muted,
            )
            if stage.pre_write:
                if ci == 0:
                    c.text(x + 230, 170, "will add\n[55, 0, 12]\nto row A", 11, theme.muted)
                else:
                    held, new = tr.delta_predict.tolist(), tr.values[2]
                    err = [b - a for a, b in zip(held, new, strict=True)]
                    c.text(
                        x + 230,
                        170,
                        "state predicts\nfor key A:\n"
                        + str([int(v) for v in held])
                        + "\nerror = new - old:\n"
                        + str([int(v) for v in err]),
                        11,
                        theme.muted,
                    )
            if stage.idx >= 3:
                c.text(
                    x + 230,
                    170,
                    "row A now\n" + str([int(v) for v in S[0].tolist()]),
                    11,
                    theme.ink,
                    weight="bold",
                )
            if stage.query:
                read = (tr.additive_read if ci == 0 else tr.delta_read).tolist()
                good = ci == 1
                edge = green if good else theme.edge
                c.rect(x + 222, 240, 122, 62, theme.panel, edge=edge, lw=1.5, radius=6)
                c.text(x + 232, 248, "read key A:", 10, theme.muted)
                color = green if good else theme.ink
                c.text(x + 232, 264, f"{int(read[0])}", 22, color, weight="bold")
                c.text(x + 282, 275, "in channel 0", 9.5, theme.muted)
        _mono(c, 40, 372, "S: [1, 6, 64, 64] float32 per layer, the same at every step", size=10)
        _mono(
            c,
            40,
            388,
            f"deltanet cache_bytes: {_fmt(s1)} B at 1 token, {_fmt(s_long)} B at 131,072 tokens  "
            f"(d_k x d_v = {_fmt(dkdv)})",
            size=10,
        )
        c.text(40, 420, stage.message, 11.5, theme.ink)
        last = si == len(_STAGES) - 1
        frames.append(Frame(c.to_image(), cfg.final_ms if last else cfg.step_ms * 2))
    return frames


def _state_tile(
    c: Canvas,
    x: float,
    y: float,
    S: object,
    th: Theme,
    color: str,
    *,
    highlight_row: int | None,
) -> None:
    arr = np.asarray(S)
    cell_w, cell_h = 56, 34
    peak = 100.0
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            v = float(arr[i, j])
            fill = mix(th.faint, color, min(1.0, 0.18 + 0.82 * abs(v) / peak)) if v else th.faint
            ink = "#ffffff" if v and abs(v) / peak > 0.45 else th.ink
            c.rect(
                x + j * cell_w,
                y + i * cell_h,
                cell_w - 3,
                cell_h - 3,
                fill,
                radius=3,
                edge=th.ink if (highlight_row == i) else None,
                lw=1.3,
            )
            if v:
                c.text(
                    x + j * cell_w + (cell_w - 3) / 2,
                    y + i * cell_h + (cell_h - 3) / 2,
                    f"{int(v)}",
                    13,
                    ink,
                    ha="center",
                    va="center",
                    weight="bold",
                )
    for i, lab in enumerate("AB"):
        c.text(
            x - 8,
            y + i * cell_h + (cell_h - 3) / 2,
            lab,
            12,
            th.muted,
            ha="right",
            va="center",
            weight="bold",
        )


# --- sparse ----------------------------------------------------------------------------------


def sparse_frames(theme: Theme, cfg: FamilyConfig | None = None, T: int = 32) -> list[Frame]:
    """Blocks are scored and the best are selected per query (MoBA and NSA)."""
    cfg = cfg or FamilyConfig()
    blk = 4
    sel = patterns.block_selection(
        T,
        moba_block=blk,
        moba_top_k=3,
        nsa_block=blk,
        compress_block=4,
        compress_stride=2,
        n_select=4,
        window=4,
    )
    purple = theme.family["sparse"]
    n_blocks = T // blk
    queries = sorted({*range(7, T, 3), T - 1})
    frames: list[Frame] = []
    tok_w = 720 / T
    for qi, t in enumerate(queries):
        c = Canvas(cfg.width, cfg.height, theme)
        _header(
            c,
            "sparse",
            "Sparse: score the blocks, read only the best",
            f"Query token {t + 1} of {T}. Blocks of {blk} tokens. Random seed-0 weights: the rule, "
            f"not a trained choice.",
        )
        for row, (title, chosen, note, scores) in enumerate(
            (
                (
                    "MoBA gate",
                    sel.moba_chosen[t],
                    f"top {sel.moba_top_k} blocks; the own block always counts",
                    sel.moba_scores[t],
                ),
                (
                    "NSA selection",
                    sel.nsa_chosen[t],
                    "4 blocks: first, own and previous are forced",
                    sel.nsa_scores[t],
                ),
            )
        ):
            y = 84 + row * 142
            c.text(40, y, title, 14, theme.ink, weight="bold")
            c.text(40 + 126, y + 3, note, 10.5, theme.muted)
            base = y + 90
            n_past = t // blk
            visible = [
                float(v) for v in scores[: n_past + 1].tolist() if abs(float(v)) != float("inf")
            ]
            if row == 0:  # gate scores can be negative: stretch the past blocks between min and max
                hi, lo = (max(visible), min(visible)) if visible else (1.0, 0.0)
            else:  # NSA block scores are non-negative: bars are proportional
                hi, lo = (max(visible) if visible else 1.0), 0.0
            for b in range(n_blocks):
                bx = 40 + b * blk * tok_w
                bw = blk * tok_w - 4
                future = b * blk > t
                is_sel = bool(chosen[b]) and not future
                own = b == t // blk
                if not future:
                    value = float(scores[b])
                    if own and row == 0:
                        height = 52.0  # +inf: the own block is always selected
                    else:
                        height = 6 + 44 * min(1.0, max(0.0, (value - lo) / (hi - lo + 1e-9)))
                    c.rect(
                        bx,
                        base - 6 - height,
                        bw,
                        height,
                        purple if is_sel else mix(theme.bg, theme.edge, 0.7),
                        radius=2,
                    )
                    if row == 0:
                        label = "own" if own else f"{float(scores[b]):.1f}"
                    else:
                        label = f"{float(scores[b]):.2f}"
                    c.text(
                        bx + bw / 2,
                        base - 9 - height,
                        label,
                        8.5,
                        theme.muted,
                        ha="center",
                        va="bottom",
                    )
                for k in range(blk):
                    ti = b * blk + k
                    if ti > t:
                        c.rect(40 + ti * tok_w, base, tok_w - 1, 22, None, edge=theme.faint, lw=1)
                        continue
                    window = row == 1 and ti > t - 4  # NSA also reads its window branch
                    color = (
                        purple
                        if is_sel
                        else (
                            mix(theme.bg, purple, 0.5) if window else mix(theme.bg, theme.edge, 0.6)
                        )
                    )
                    edge = theme.ink if ti == t else (purple if window and not is_sel else None)
                    c.rect(40 + ti * tok_w, base, tok_w - 1, 22, color, edge=edge, lw=1.5)
                c.text(bx + bw / 2, base + 26, f"block {b}", 8.5, theme.muted, ha="center")
            reads = sum(
                1
                for ti in range(t + 1)
                if (bool(chosen[ti // blk]) and ti // blk * blk <= t) or (row == 1 and ti > t - 4)
            )
            c.text(
                752,
                y + 3,
                f"reads {reads} of {t + 1} keys",
                11,
                theme.ink,
                ha="right",
                weight="bold",
            )
        lx = 40.0
        for label, color in (
            ("read: chosen block", purple),
            ("read: NSA window branch", mix(theme.bg, purple, 0.5)),
            ("skipped", mix(theme.bg, theme.edge, 0.6)),
        ):
            c.rect(lx, 366, 12, 12, color, radius=2)
            c.text(lx + 18, 365, label, 10, theme.muted)
            lx += 18 + 7.0 * len(label) + 22
        _mono(
            c,
            40,
            392,
            f"MoBA gate scores: {list(patterns_shape(sel, 0))}   NSA selected: "
            f"{list(patterns_shape(sel, 1))}",
            size=10,
        )
        c.text(
            40,
            414,
            "MoBA scores a block by the query dotted with its mean key. NSA ranks blocks by the "
            "attention its compressed branch gave them.",
            10.5,
            theme.muted,
        )
        frames.append(Frame(c.to_image(), cfg.final_ms if qi == len(queries) - 1 else cfg.step_ms))
    return frames


def patterns_shape(sel: patterns.BlockSelection, which: int) -> tuple[int, ...]:
    """Shapes of the real tensors behind the picture, batch and head dimensions included."""
    cfg = patterns.CFG
    if which == 0:
        return (1, cfg.n_heads, sel.T, sel.moba_scores.shape[-1])
    return (1, cfg.n_kv_heads, sel.T, sel.nsa_chosen.shape[-1])


FAMILY_FIGURES: dict[str, Callable[..., list[Frame]]] = {
    "softmax": softmax_frames,
    "latent": latent_frames,
    "window": window_frames,
    "state": state_frames,
    "sparse": sparse_frames,
}
