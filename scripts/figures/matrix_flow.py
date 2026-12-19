"""The matrix-flow infographic: one token path through one attention layer, with insets that
show where each family changes the picture.

Shapes follow the code (``attnlab.attention.mha``): ``B`` batch, ``T`` tokens, ``H`` query heads,
``H_kv`` key/value heads, ``d`` head size. The little pictures in the insets are drawn from
the same extraction functions as the hero animation (:mod:`figures.patterns`).
"""

from __future__ import annotations

import textwrap

from . import patterns
from .canvas import Canvas
from .style import Theme, mix

WIDTH, HEIGHT = 1000, 944
FS = 13.5  # smallest text; the figure renders at about 0.89 of this in a GitHub README
MONO = 13.5


def _box(
    c: Canvas,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    sub: str = "",
    *,
    fill: str | None = None,
    edge: str | None = None,
) -> None:
    th = c.theme
    c.rect(x, y, w, h, fill or th.panel, edge=edge or th.edge, lw=1.3, radius=7)
    if sub:
        c.text(x + w / 2, y + h / 2 - 9, title, 15, th.ink, ha="center", va="center", weight="bold")
        c.text(x + w / 2, y + h / 2 + 12, sub, FS, th.muted, ha="center", va="center")
    else:
        c.text(x + w / 2, y + h / 2, title, 15, th.ink, ha="center", va="center", weight="bold")


def _shape(c: Canvas, x: float, y: float, label: str, ha: str = "center") -> None:
    """A tensor shape printed just above the point ``(x, y)``."""
    c.text(x, y - 4, label, MONO, c.theme.muted, ha=ha, va="bottom", mono=True)


def _line_arrow(c: Canvas, x0: float, y0: float, x1: float, y1: float, label: str = "") -> None:
    c.arrow(x0, y0, x1, y1, c.theme.muted, lw=1.6, head=8)
    if label:
        _shape(c, (x0 + x1) / 2, min(y0, y1), label)


def _badge(c: Canvas, x: float, y: float, n: int, color: str) -> None:
    """A numbered disc that ties a card to the part of the flow it describes."""
    c.marker(x, y, "o", 24, color)
    c.text(x, y, str(n), 13.5, "#ffffff", ha="center", va="center", weight="bold", z=6)


def _card(
    c: Canvas,
    x: float,
    y: float,
    w: float,
    h: float,
    n: int,
    family: str,
    title: str,
    body: str,
    text_w: float | None = None,
) -> None:
    th = c.theme
    col = th.family[family]
    c.rect(x, y, w, h, th.panel, edge=col, lw=1.5, radius=8)
    _badge(c, x + 22, y + 24, n, col)
    title_lines = textwrap.wrap(title, int((w - 56) / 8.4))
    c.text(x + 42, y + 12, "\n".join(title_lines), 14.5, th.ink, weight="bold", linespacing=1.25)
    body_y = y + 22 + 21 * len(title_lines) + 8
    wrapped = textwrap.wrap(body, int(((text_w or w) - 28) / 7.9))
    c.text(x + 14, body_y, "\n".join(wrapped), FS, th.muted, linespacing=1.4)


def _mini_grid(
    c: Canvas, x: float, y: float, pat: patterns.Pattern, color: str, cell: float = 6.0
) -> None:
    th = c.theme
    T = pat.levels.shape[0]
    future, skipped = mix(th.bg, th.faint, 0.6), mix(th.bg, th.edge, 0.7)
    colors = [
        [future if j > i else (color if pat.levels[i, j] > 0 else skipped) for j in range(T)]
        for i in range(T)
    ]
    c.cells(x, y, cell, colors)


def build_matrix_flow(theme: Theme) -> str:
    th = theme
    c = Canvas(WIDTH, HEIGHT, th, base_width=WIDTH)
    blue, orange, purple, green = (
        th.family[k] for k in ("softmax", "restricted", "sparse", "state")
    )
    qkv_fill = mix(th.bg, blue, 0.18)

    c.text(30, 12, "One token's path through one attention layer", 22, th.ink, weight="bold")
    c.text(
        30,
        46,
        "Boxes are operations, arrows carry tensors and their shapes. The numbered cards below",
        FS,
        th.muted,
    )
    c.text(30, 66, "show where each family changes the picture.", FS, th.muted)

    # geometry -------------------------------------------------------------------------------
    y1, y2, gut = 180.0, 350.0, 286.0
    bh = 64.0
    xb = (30.0, 90.0)
    wx, ww, wh, wgap = 230.0, 86.0, 32.0, 6.0
    w_top = [y1 - 38 - wh / 2 + i * (wh + wgap) for i in range(3)]
    w_mid = [t + wh / 2 for t in w_top]
    qx, qw = 436.0, 52.0
    sx, sw, sh = 608.0, 120.0, 84.0
    mx, mw = 848.0, 82.0
    smx, smw = 40.0, 110.0
    vx, vw = 250.0, 140.0
    gx, gw = 490.0, 120.0
    ox, ow = 720.0, 80.0
    yx, yw = 920.0, 56.0

    # row 1: x -> W -> Q K V -> scores -> mask -----------------------------------------------
    _box(c, xb[0], y1 - bh / 2, xb[1] - xb[0], bh, "x", "tokens")
    trunk = wx - 24
    c.line([(xb[1], y1), (trunk, y1)], th.muted, lw=1.6)
    c.line([(trunk, w_mid[0]), (trunk, w_mid[2])], th.muted, lw=1.6)
    for yy in w_mid:
        c.arrow(trunk, yy, wx, yy, th.muted, lw=1.6, head=8)
    _shape(c, (xb[1] + trunk) / 2, y1, "[B,T,d_model]")
    for i, name in enumerate(("W_q", "W_k", "W_v")):
        _box(c, wx, w_top[i], ww, wh, name)
    for i, name in enumerate(("Q", "K", "V")):
        _box(c, qx, w_top[i], qw, wh, name, fill=qkv_fill, edge=blue)
    for yy, shp in zip(w_mid, ("[B,H,T,d]", "[B,H_kv,T,d]", "[B,H_kv,T,d]"), strict=True):
        _line_arrow(c, wx + ww, yy, qx, yy, shp)
    _box(c, sx, y1 - sh / 2, sw, sh, "scores", "Q Kᵀ / √d")
    _line_arrow(c, qx + qw, w_mid[0], sx, w_mid[0], "[B,H,T,d]")
    _line_arrow(c, qx + qw, w_mid[1], sx, w_mid[1], "[B,H_kv,T,d]")
    _line_arrow(c, sx + sw, y1, mx, y1, "[B,H,T,T]")
    _box(c, mx, y1 - bh / 2, mw, bh, "mask", "causal")

    # carriage return: mask -> softmax, with a hop where V crosses it ---------------------------
    v_cx = qx + qw / 2
    dot_cx = vx + vw / 2
    right = mx + mw
    c.line([(right, y1), (right + 22, y1), (right + 22, gut), (dot_cx + 9, gut)], th.muted, lw=1.6)
    c.line([(dot_cx - 9, gut), (smx + smw / 2, gut)], th.muted, lw=1.6)
    c.arrow(smx + smw / 2, gut, smx + smw / 2, y2 - bh / 2, th.muted, lw=1.6, head=8)
    c.text(
        700,
        gut - 4,
        "masked scores  [B,H,T,T]",
        MONO,
        th.muted,
        ha="center",
        va="bottom",
        mono=True,
    )
    # V: down, left, then down through the gutter into the weighted sum
    v_bottom, v_turn = w_top[2] + wh, 256.0
    c.line([(v_cx, v_bottom), (v_cx, v_turn), (dot_cx, v_turn)], th.muted, lw=1.6)
    c.arrow(dot_cx, v_turn, dot_cx, y2 - bh / 2, th.muted, lw=1.6, head=8)
    c.text(dot_cx + 12, v_turn + 2, "V  [B,H_kv,T,d]", MONO, th.muted, mono=True)

    # row 2: softmax -> weights . V -> merge -> W_o -> y ----------------------------------------
    _box(c, smx, y2 - bh / 2, smw, bh, "softmax", "per row")
    _line_arrow(c, smx + smw, y2, vx, y2, "[B,H,T,T]")
    _box(c, vx, y2 - bh / 2, vw, bh, "weights · V", "weighted sum")
    _line_arrow(c, vx + vw, y2, gx, y2, "[B,H,T,d]")
    _box(c, gx, y2 - bh / 2, gw, bh, "merge heads", "H · d")
    _line_arrow(c, gx + gw, y2, ox, y2, "[B,T,H·d]")
    _box(c, ox, y2 - bh / 2, ow, bh, "W_o", "projection")
    _line_arrow(c, ox + ow, y2, yx, y2, "[B,T,d_model]")
    _box(c, yx, y2 - bh / 2, yw, bh, "y")

    # numbered frames on the flow -------------------------------------------------------------
    def frame(x: float, y: float, w: float, h: float, n: int, col: str) -> None:
        c.rect(x, y, w, h, None, edge=col, lw=2.0, radius=9)
        _badge(c, x + 2, y + 2, n, col)

    stack_h = 3 * wh + 2 * wgap + 12
    frame(wx - 6, w_top[0] - 6, ww + 12, stack_h, 1, blue)
    frame(qx - 6, w_top[0] - 6, qw + 12, stack_h, 2, blue)
    frame(sx - 6, y1 - sh / 2 - 6, sw + 12, sh + 12, 3, purple)
    frame(mx - 6, y1 - bh / 2 - 6, mw + 12, bh + 12, 4, orange)
    frame(smx - 6, y2 - bh / 2 - 6, vx + vw - smx + 12, bh + 12, 5, green)

    # cards ---------------------------------------------------------------------------------
    cy, ch, cw = 432.0, 214.0, 300.0
    xs = (30.0, 350.0, 670.0)
    _card(
        c,
        xs[0],
        cy,
        cw,
        ch,
        1,
        "softmax",
        "MLA: compress K and V",
        "x is squeezed into one latent c_kv [B,T,d_c]; each head's K and V are rebuilt from it. "
        "The cache holds the latent plus one shared rotary key.",
    )
    _card(
        c,
        xs[1],
        cy,
        cw,
        ch,
        2,
        "softmax",
        "GQA, MQA: share K and V",
        "H_kv < H: a group of query heads reads the same K and V. MQA is H_kv = 1. "
        "The cache shrinks by H / H_kv.",
    )
    _card(
        c,
        xs[2],
        cy,
        cw,
        ch,
        3,
        "sparse",
        "DSA, NSA, MoBA, CSA: select keys first",
        "An indexer, a block gate or a compressed branch picks which keys get scored. "
        "The rest are never read.",
    )
    my = cy + ch - 30
    c.rect(xs[0] + 16, my - 5, 56, 12, mix(th.bg, blue, 0.35))
    c.arrow(xs[0] + 78, my + 1, xs[0] + 112, my + 1, th.muted, lw=1.4, head=6)
    c.rect(xs[0] + 118, my - 5, 22, 12, blue)
    c.arrow(xs[0] + 146, my + 1, xs[0] + 180, my + 1, th.muted, lw=1.4, head=6)
    c.rect(xs[0] + 186, my - 10, 44, 9, qkv_fill, edge=blue, lw=1.0)
    c.rect(xs[0] + 186, my + 1, 44, 9, qkv_fill, edge=blue, lw=1.0)
    for i in range(6):
        c.rect(
            xs[1] + 20 + i * 18, my - 22, 13, 13, mix(th.bg, blue, 1.0 if i < 3 else 0.55), radius=2
        )
    for g in range(2):
        gx0 = xs[1] + 20 + g * 54
        c.rect(gx0 + 4, my + 4, 38, 10, mix(th.bg, blue, 1.0 if g == 0 else 0.55), radius=2)
        for k in range(3):
            c.line(
                [(xs[1] + 20 + (g * 3 + k) * 18 + 6, my - 8), (gx0 + 23, my + 4)],
                th.muted,
                lw=1.0,
                alpha=0.7,
            )
    for i in range(16):
        c.rect(
            xs[2] + 16 + i * 16.5,
            my - 8,
            13.5,
            20,
            purple if i in (1, 2, 8, 9, 14, 15) else mix(th.bg, th.edge, 0.7),
        )

    cy2, ch2 = cy + ch + 16, 196.0
    _card(
        c,
        xs[0],
        cy2,
        cw,
        ch2,
        4,
        "restricted",
        "Window, sinks, sparse: change the mask",
        "The mask says which keys a query may read.",
    )
    thumbs = (
        patterns.full_causal(8),
        patterns.sliding_window(8, 3),
        patterns.sparse_strided(8, 3),
        patterns.streaming(8, 2, 3),
    )
    names = ("causal", "window", "strided", "sinks")
    for i, pat in enumerate(thumbs):
        tx = xs[0] + 16 + i * 70
        _mini_grid(c, tx, cy2 + 108, pat, orange, cell=7.0)
        c.text(tx + 28, cy2 + 108 + 62, names[i], 12.5, th.muted, ha="center")
    _card(
        c,
        xs[1],
        cy2,
        620,
        ch2,
        5,
        "state",
        "Linear, GLA, DeltaNet, KDA: replace softmax with a state",
        "There is no QKᵀ and no softmax. Each token updates a fixed state S [d_k, d_v] in place "
        "and the query reads it, o = Sᵀq. The cache stops growing; exact recall of old tokens "
        "is what is traded away.",
        text_w=450,
    )
    for i in range(4):
        for j in range(3):
            c.rect(
                xs[1] + 470 + j * 36,
                cy2 + 70 + i * 26,
                33,
                23,
                mix(th.bg, green, 0.25 + 0.15 * ((i * 3 + j) % 5)),
            )
    c.text(xs[1] + 470, cy2 + 70 + 4 * 26 + 4, "S [d_k, d_v]", MONO, th.muted, mono=True)

    c.text(
        30,
        HEIGHT - 52,
        "B batch, T tokens, H query heads, H_kv key/value heads, d head size,",
        FS,
        th.muted,
    )
    c.text(
        30, HEIGHT - 30, "d_model model width. Shapes as in attnlab.attention.mha.", FS, th.muted
    )
    return c.to_svg()
