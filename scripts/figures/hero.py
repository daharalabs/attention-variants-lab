"""The hero animation: one 16 x 16 grid that morphs from mechanism to mechanism.

Every grid is the allowed-key matrix of the real mixer (see :mod:`figures.patterns`); the last
frame swaps the grid for a fixed-size state tile from the real delta-rule kernel. Each
mechanism holds for a moment and crossfades into the next. Years come from the knowledge-base
registry (the ``launch_date`` of the entry named by ``slug``).
"""

from __future__ import annotations

import textwrap
from dataclasses import dataclass
from datetime import date

import numpy as np
import torch
from PIL import Image

from attnlab.attention._recurrent import delta_rule_recurrent
from attnlab.kb.registry import load_registry

from . import patterns
from .canvas import Canvas
from .gif import Frame
from .style import FAMILY_LABEL, FAMILY_MARKER, Theme, hex_to_rgb, mix

BASE_W, BASE_H = 800, 420


@dataclass(frozen=True)
class HeroConfig:
    """Output size and timing; the defaults are what ships in the README."""

    width: int = BASE_W
    height: int = BASE_H
    seq_len: int = 16
    hold_ms: int = 1200
    fade_frames: int = 6
    fade_ms: int = 70


@dataclass
class Mech:
    """One stop of the animation."""

    key: str
    title: str
    detail: str
    family: str
    slug: str | None  # registry entry the year comes from; None when there is none
    year_label: str
    caption: str
    stat: str
    pattern: patterns.Pattern | None = None
    state: np.ndarray | None = None
    launched: date | None = None  # what the stops are ordered by


#: Date used to place naive top-k (no registry entry): the Explicit Sparse Transformer, arXiv
#: 1912.11637, December 2019. Only its position between 2019-04 and 2020-06 matters.
TOPK_DATE = date(2019, 12, 1)


def registry_dates() -> dict[str, date]:
    """``slug -> launch_date`` for every registry entry."""
    return {e.slug: e.launch_date for e in load_registry()}


def registry_years() -> dict[str, int]:
    """``slug -> year of launch_date`` for every registry entry."""
    return {e.slug: e.launch_date.year for e in load_registry()}


def state_tile(d: int = 8, T: int = 16) -> np.ndarray:
    """Final ``[d, d]`` state of the real delta-rule recurrence on seeded unit keys, |S| in 0..1."""
    g = torch.Generator().manual_seed(patterns.SEED)
    k = torch.randn(1, 1, T, d, generator=g, dtype=torch.float64)
    k = k / k.norm(dim=-1, keepdim=True)
    v = torch.randn(1, 1, T, d, generator=g, dtype=torch.float64)
    q = torch.randn(1, 1, T, d, generator=g, dtype=torch.float64)
    beta = torch.full((1, 1, T), 0.6, dtype=torch.float64)
    _, state = delta_rule_recurrent(q, k, v, beta)
    s = state[0, 0].abs().numpy()
    return np.asarray(s / s.max())


def build_mechanisms(cfg: HeroConfig) -> list[Mech]:
    """The ten stops, in the order the README tells the story."""
    T = cfg.seq_len
    years = registry_years()

    def year(slug: str) -> str:
        return str(years[slug])

    p = patterns
    nsa_kw = {
        "compress_block": 4,
        "compress_stride": 2,
        "select_block": 2,
        "n_select": 4,
        "window": 3,
    }
    csa_kw = {"compress_ratio": 2, "indexer_heads": 2, "indexer_dim": 8, "top_k": 3, "window": 3}
    mechs = [
        Mech(
            "mha",
            "Multi-head attention",
            "full causal mask",
            "softmax",
            "scaled-dot-product-mha",
            year("scaled-dot-product-mha"),
            "Every query reads every earlier key. Exact, but the cache and the work grow with the "
            "length.",
            "",
            p.full_causal(T),
        ),
        Mech(
            "sliding_window",
            "Sliding window",
            "window W = 4",
            "restricted",
            "sliding-window-attention-mistral",
            year("sliding-window-attention-mistral"),
            "Each query reads only the last W keys. The cache stops growing, but nothing older is "
            "visible.",
            "",
            p.sliding_window(T, 4),
        ),
        Mech(
            "streaming_sink",
            "StreamingLLM",
            "2 sinks + window W = 4",
            "restricted",
            "attention-sinks",
            year("attention-sinks"),
            "Keeps the first tokens as sinks next to the window. A steady stream, but no longer "
            "memory.",
            "",
            p.streaming(T, 2, 4),
        ),
        Mech(
            "sparse_strided",
            "Sparse Transformer",
            "strided pattern, stride 4",
            "restricted",
            "sparse-transformer",
            year("sparse-transformer"),
            "A hand-designed local plus strided pattern. Cheaper, but only as good as the pattern "
            "fits the data.",
            "",
            p.sparse_strided(T, 4),
        ),
        Mech(
            "topk",
            "Top-k attention",
            "k = 3 best keys per query",
            "sparse",
            None,
            "2019, not in the registry",
            "Each query keeps its k best-scoring keys. It still scores every key to find them, so "
            "it saves nothing.",
            "",
            p.top_k(T, 3),
        ),
        Mech(
            "moba",
            "MoBA",
            "blocks of 4, top 2 blocks",
            "sparse",
            "moba",
            year("moba"),
            "A parameter-free gate picks key blocks per query. The cache does not shrink: any "
            "block may be picked.",
            "",
            p.moba(T, 4, 2),
        ),
        Mech(
            "nsa",
            "NSA",
            "compressed + selected + window",
            "sparse",
            "nsa",
            year("nsa"),
            "Three branches mixed by a gate: a coarse view, chosen blocks, and the recent window. "
            "Trained sparse from the start.",
            "",
            p.nsa(T, **nsa_kw),
        ),
        Mech(
            "dsa",
            "DSA",
            "lightning indexer, top 3 keys",
            "sparse",
            "dsa",
            year("dsa"),
            "A small learned indexer picks each query's keys, so attention is O(n\u00b7k). The "
            "indexer itself is O(n\u00b2).",
            "",
            p.dsa(T, 3),
        ),
        Mech(
            "csa",
            "CSA",
            "entries of 2 tokens, top 3 + window",
            "sparse",
            "deepseek-v4-csa",
            year("deepseek-v4-csa"),
            "Compress the keys first, select among the compressed entries, add a window. Tiny "
            "cache, more machinery.",
            "",
            p.csa(T, **csa_kw),
        ),
        Mech(
            "state",
            "Linear / recurrent",
            "state, not a grid",
            "state",
            "linear-attention",
            year("linear-attention"),
            "No keys are kept. Each token updates one fixed d by d state in place. Exact recall of "
            "old facts is what is lost.",
            "",
            None,
            state_tile(8, T),
        ),
    ]
    dates = registry_dates()
    for m in mechs:
        m.launched = dates[m.slug] if m.slug else TOPK_DATE
        if m.pattern is not None:
            pat = m.pattern
            extra = f" + {pat.summaries} compressed entries" if pat.summaries else ""
            m.stat = f"reads {pat.reads} of {pat.causal_cells} keys ({pat.share:.0%}){extra}"
        else:
            n = m.state.shape[0] if m.state is not None else 8
            m.stat = f"{n * n} numbers per head, vs {2 * T * n} for a {T}-token KV cache"
    # Launch order, as the registry dates it; a stable sort keeps the listed order for ties.
    mechs.sort(key=lambda m: m.launched or TOPK_DATE)
    return mechs


# --- drawing ---------------------------------------------------------------------------------


def _rgb(color: str) -> np.ndarray:
    return np.array(hex_to_rgb(color))


def grid_canvas(levels: np.ndarray, theme: Theme, family_color: str, cell: int) -> np.ndarray:
    """A ``T*cell`` square RGB canvas (floats 0..1) of the grid: future, skipped and read cells."""
    T = levels.shape[0]
    size = T * cell
    img = np.tile(_rgb(theme.bg), (size, size, 1))
    gap = max(1, cell // 10)
    future = _rgb(mix(theme.bg, theme.faint, 0.55))
    skipped = _rgb(mix(theme.bg, theme.edge, 0.55))
    fam = _rgb(family_color)
    for i in range(T):
        for j in range(T):
            color = future if j > i else skipped + (fam - skipped) * float(levels[i, j])
            img[i * cell : (i + 1) * cell - gap, j * cell : (j + 1) * cell - gap] = color
    return img


def state_canvas(state: np.ndarray, theme: Theme, family_color: str, size: int) -> np.ndarray:
    """The fixed-size state tile, centred on a square canvas of ``size`` pixels."""
    d = state.shape[0]
    cell = int(size * 0.62 / d)
    img = np.tile(_rgb(theme.bg), (size, size, 1))
    off = (size - d * cell) // 2
    fam = _rgb(family_color)
    base = _rgb(mix(theme.bg, theme.edge, 0.55))
    gap = max(1, cell // 10)
    for i in range(d):
        for j in range(d):
            v = float(state[i, j]) ** 0.55
            img[
                off + i * cell : off + (i + 1) * cell - gap,
                off + j * cell : off + (j + 1) * cell - gap,
            ] = base + (fam - base) * v
    return img


def mech_canvas(m: Mech, theme: Theme, size: int, T: int) -> np.ndarray:
    color = theme.family[m.family]
    if m.pattern is not None:
        cell = size // T
        canvas = np.tile(_rgb(theme.bg), (size, size, 1))
        g = grid_canvas(m.pattern.levels.numpy(), theme, color, cell)
        canvas[: g.shape[0], : g.shape[1]] = g
        return canvas
    assert m.state is not None
    return state_canvas(m.state, theme, color, size)


def render_frame(
    cfg: HeroConfig,
    theme: Theme,
    mechs: list[Mech],
    index: int,
    nxt: int,
    t: float,
    canvases: dict[tuple[str, int], np.ndarray],
) -> Image.Image:
    """One frame: mechanism ``index`` fading into ``nxt`` by amount ``t`` (0 = fully ``index``)."""
    c = Canvas(cfg.width, cfg.height, theme, base_width=BASE_W)
    gx, gy = 44, 78
    # Dip through an empty grid instead of averaging the two pictures: averaging blue with orange
    # gives mud, and the dip keeps every intermediate frame readable.
    neutral = canvases[(theme.name, -1)]
    if t < 0.5:
        blend = canvases[(theme.name, index)] * (1 - 2 * t) + neutral * (2 * t)
    else:
        blend = neutral * (2 - 2 * t) + canvases[(theme.name, nxt)] * (2 * t - 1)
    c.image(blend, gx, gy)

    c.text(44, 14, "Which keys can each query read?", 19, theme.ink, weight="bold")
    c.text(
        44,
        41,
        "In launch order, 16 tokens, read from this repo's own mixers.",
        10.5,
        theme.muted,
    )

    # the old mechanism owns the text in the first half of the fade, the new one after it
    a, b = mechs[index], mechs[nxt]
    cur, alpha = (a, 1 - 2 * t) if t < 0.5 else (b, 2 * t - 1)
    alpha = max(0.0, min(1.0, alpha))
    fam = theme.family[cur.family]

    if cur.pattern is not None:
        c.text(gx + 1, gy - 7, "queries \u2193", 10.5, theme.muted, alpha=alpha, va="bottom")
        c.text(
            gx + 304, gy - 7, "keys \u2192", 10.5, theme.muted, alpha=alpha, va="bottom", ha="right"
        )
    else:
        c.text(
            gx + 1,
            gy - 7,
            "state S (d_k x d_v), updated in place",
            10.5,
            theme.muted,
            alpha=alpha,
            va="bottom",
        )

    rx = 396
    c.marker(rx + 6, 92, FAMILY_MARKER[cur.family], 11, fam, alpha)
    c.text(rx + 20, 85, FAMILY_LABEL[cur.family], 11, theme.muted, alpha=alpha)
    c.text(rx, 108, cur.year_label, 15, fam, alpha=alpha, weight="bold")
    c.text(rx, 130, cur.title, 26, theme.ink, alpha=alpha, weight="bold")
    c.text(rx, 166, cur.detail, 12, theme.muted, alpha=alpha)
    c.text(
        rx,
        196,
        "\n".join(textwrap.wrap(cur.caption, 44)),
        13.5,
        theme.ink,
        alpha=alpha,
        linespacing=1.45,
    )
    c.text(rx, 318, cur.stat, 12, theme.ink, alpha=alpha)
    track = mix(theme.bg, theme.edge, 0.55)
    c.rect(rx, 340, 372, 9, track)
    share = (
        cur.pattern.share if cur.pattern is not None else 64 / 256
    )  # state vs a 16-token KV cache
    c.rect(rx, 340, 372 * share, 9, fam, alpha=alpha)
    if cur.pattern is not None:  # legend of the three cell states
        lx = float(rx)
        for label, color in (
            ("read", fam),
            ("skipped", track),
            ("masked (future)", mix(theme.bg, theme.faint, 0.55)),
        ):
            c.rect(lx, 364, 11, 11, color, alpha=alpha)
            c.text(lx + 16, 363, label, 10.5, theme.muted, alpha=alpha)
            lx += 16 + 7.2 * len(label) + 18

    # progress dots: one per mechanism, the current one larger
    for i, m in enumerate(mechs):
        active = (i == index and t < 0.5) or (i == nxt and t >= 0.5)
        color = theme.family[m.family]
        c.marker(
            rx + 6 + i * 24,
            402,
            FAMILY_MARKER[m.family],
            11 if active else 6.5,
            color if active else mix(theme.bg, color, 0.55),
        )
    return c.to_image()


def hero_frames(theme: Theme, cfg: HeroConfig | None = None) -> list[Frame]:
    """All frames of the hero animation for ``theme``: a hold, then ``fade_frames`` of crossfade."""
    cfg = cfg or HeroConfig()
    mechs = build_mechanisms(cfg)
    size = round(304 * cfg.width / BASE_W)
    canvases = {
        (theme.name, i): mech_canvas(m, theme, size, cfg.seq_len) for i, m in enumerate(mechs)
    }
    empty = np.zeros((cfg.seq_len, cfg.seq_len))
    neutral = np.tile(_rgb(theme.bg), (size, size, 1))
    cells = grid_canvas(empty, theme, theme.family["softmax"], size // cfg.seq_len)
    neutral[: cells.shape[0], : cells.shape[1]] = cells
    canvases[(theme.name, -1)] = neutral
    frames: list[Frame] = []
    n = len(mechs)
    for i in range(n):
        nxt = (i + 1) % n
        frames.append(Frame(render_frame(cfg, theme, mechs, i, i, 0.0, canvases), cfg.hold_ms))
        for f in range(1, cfg.fade_frames + 1):
            t = f / (cfg.fade_frames + 1)
            frames.append(Frame(render_frame(cfg, theme, mechs, i, nxt, t, canvases), cfg.fade_ms))
    return frames
