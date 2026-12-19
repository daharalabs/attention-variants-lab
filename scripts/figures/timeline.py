"""The timeline strip: every mechanism the lab implements, placed by registry launch date.

Markers sit on a year ribbon, coloured and shaped by family. Labels hang above or below it and
are staggered into rows so that none overlap and no leader line crosses another label (see
:func:`place_labels`). The bands at the top are an editorial summary of what the field was
optimising; their bounds are registry dates (named below).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from attnlab.kb.registry import Entry, load_registry

from .canvas import Canvas
from .style import FAMILIES, FAMILY_LABEL, FAMILY_MARKER, Theme

# Designed at 1000 px so that GitHub's roughly 888 px column scales it by 0.89: every text is at
# least 13.5 px here, so at least 12 px when rendered.
WIDTH = 1000
X0, X1 = 40.0, 870.0  # the ribbon; the right margin leaves room for the last labels
FONT = 13.5
ROW = 25.0  # vertical pitch of the label rows
N_ROWS = 5
BAND_TOP, BAND_PITCH = 78.0, 29.0
RIBBON = 26.0
AXIS_Y = BAND_TOP + 6 * BAND_PITCH + 36 + N_ROWS * ROW + RIBBON / 2
HEIGHT = int(AXIS_Y + RIBBON / 2 + 30 + N_ROWS * ROW + 20 + 28 + 90)
START, END = date(2017, 1, 1), date(2027, 1, 1)


@dataclass(frozen=True)
class Item:
    """One marker: a registry entry shown under the name of the mechanism the lab built from it."""

    slug: str
    label: str
    family: str


#: Mechanisms implemented in the lab, grouped as in the README tables. ``slug`` is the registry
#: entry whose ``launch_date`` places the marker; one slug can stand for several registered
#: names (``sparse_strided`` and ``sparse_fixed`` are both the Sparse Transformer; the sink-logit
#: window is gpt-oss). The naive ``topk`` baseline has no registry entry, so it has no marker.
ITEMS: tuple[Item, ...] = (
    Item("scaled-dot-product-mha", "MHA", "softmax"),
    Item("mqa", "MQA", "softmax"),
    Item("gqa", "GQA", "softmax"),
    Item("mla", "MLA", "softmax"),
    Item("differential-transformer", "Differential", "softmax"),
    Item("gated-attention", "Gated attention", "softmax"),
    Item("sparse-transformer", "Sparse Transformer", "restricted"),
    Item("sliding-window-attention-mistral", "Sliding window", "restricted"),
    Item("attention-sinks", "StreamingLLM", "restricted"),
    Item("gpt-oss", "gpt-oss sinks", "restricted"),
    Item("nsa", "NSA", "sparse"),
    Item("moba", "MoBA", "sparse"),
    Item("dsa", "DSA", "sparse"),
    Item("deepseek-v4-csa", "CSA", "sparse"),
    Item("linear-attention", "Linear attention", "state"),
    Item("gla", "GLA", "state"),
    Item("deltanet", "DeltaNet", "state"),
    Item("gated-deltanet", "Gated DeltaNet", "state"),
    Item("kimi-linear", "Kimi Delta Attention", "state"),
    Item("lightninglm-v4", "LightningLM V4", "state"),
    Item("learned-abs-pos", "Learned", "positional"),
    Item("sinusoidal-pe", "Sinusoidal", "positional"),
    Item("shaw-relative-pos", "Shaw", "positional"),
    Item("t5-relative-bias", "T5 bias", "positional"),
    Item("rope", "RoPE", "positional"),
    Item("alibi", "ALiBi", "positional"),
    Item("nope-length-generalization", "NoPE", "positional"),
    Item("position-interpolation", "RoPE-PI", "positional"),
    Item("ntk-aware-rope", "NTK-aware", "positional"),
    Item("dynamic-ntk-rope", "Dynamic NTK", "positional"),
    Item("yarn", "YaRN", "positional"),
    Item("drope", "DroPE", "positional"),
)

#: Marker labels that hang above the ribbon; the rest hang below. The split is not by family: it
#: was found by a seeded search for the assignment that needs the fewest label rows (five on each
#: side), so that long labels stay at full size. ``test_timeline_fits_in_its_rows`` keeps it valid.
ABOVE = frozenset(
    {
        "attention-sinks",
        "deepseek-v4-csa",
        "dsa",
        "dynamic-ntk-rope",
        "gated-attention",
        "gpt-oss",
        "learned-abs-pos",
        "lightninglm-v4",
        "linear-attention",
        "mla",
        "mqa",
        "ntk-aware-rope",
        "rope",
        "scaled-dot-product-mha",
        "sinusoidal-pe",
        "sliding-window-attention-mistral",
        "t5-relative-bias",
    }
)

#: What the field was optimising, as bands between two registry entries (first, last anchor).
#: This is editorial: it names the dominant concern of each stretch, and the stretches overlap.
BANDS: tuple[tuple[str, str, str], ...] = (
    ("exactness", "scaled-dot-product-mha", "mqa"),
    ("decode memory", "mqa", "mla"),
    ("length", "rope", "attention-sinks"),
    ("recurrent state returns", "mamba", "kimi-linear"),
    ("sparsity", "nsa", "dsa"),
    ("compression", "deepseek-v4-csa", ""),  # open-ended: runs to the end of the axis
)


def x_of(d: date) -> float:
    """Horizontal position of a date on the ribbon."""
    return X0 + (X1 - X0) * (d - START).days / (END - START).days


def place_labels(xs: list[float], widths: list[float], n_rows: int, pad: float = 8.0) -> list[int]:
    """Pick a row for each label (row 0 is next to the ribbon) so that nothing collides.

    ``xs`` are the marker positions in ascending order and ``widths`` the label widths; a label
    starts just right of its leader line. Two rules keep the picture clean: labels in one row do
    not overlap, and the leader line of a label never crosses a label in a lower row. Both hold
    if each label goes one row below the lowest row still occupied at its x (and in the top row
    when nothing is), so a run of crowded labels steps down like a staircase. Raises
    ``ValueError`` if a cluster is too dense for ``n_rows``.
    """
    ends: list[float] = [-1e9] * n_rows
    rows: list[int] = []
    for x, w in zip(xs, widths, strict=True):
        occupied = [r for r in range(n_rows) if ends[r] > x - pad]
        row = (min(occupied) - 1) if occupied else n_rows - 1
        if row < 0:
            raise ValueError(f"label at x={x:.0f} does not fit in {n_rows} rows")
        rows.append(row)
        ends[row] = x + 4 + w
    return rows


def _measure(c: Canvas, text: str, size: float) -> float:
    """Width in base pixels of ``text`` at ``size``."""
    t = c.text(0, 0, text, size, c.theme.ink)
    renderer = c.fig.canvas.get_renderer()  # type: ignore[attr-defined]
    width = float(t.get_window_extent(renderer).width) / c.s
    t.remove()
    return width


def registry_dates() -> dict[str, date]:
    return {e.slug: e.launch_date for e in load_registry()}


def build_timeline(theme: Theme, entries: list[Entry] | None = None) -> str:
    """The timeline as an SVG string for ``theme``."""
    dates = {e.slug: e.launch_date for e in (entries if entries is not None else load_registry())}
    c = Canvas(WIDTH, HEIGHT, theme, base_width=WIDTH)
    c.text(X0, 12, "Every mechanism in the lab, by launch date", 22, theme.ink, weight="bold")
    c.text(
        X0,
        44,
        "Launch dates come from the knowledge-base registry. Bands: what the field was optimising.",
        FONT,
        theme.muted,
    )

    # --- priority bands (a staircase; overlapping stretches are fine) ---
    for i, (name, first, last) in enumerate(BANDS):
        xa = x_of(dates[first])
        xb = x_of(dates[last]) if last else X1
        y = BAND_TOP + i * BAND_PITCH
        c.rect(xa, y, xb - xa, 24, theme.panel, edge=theme.edge, lw=1, radius=5)
        c.rect(xa, y, 4, 24, theme.muted, radius=2)
        w = _measure(c, name, FONT)
        if w + 20 <= xb - xa:
            c.text(xa + 12, y + 12, name, FONT, theme.ink, va="center", weight="bold")
        else:
            c.text(xa - 8, y + 12, name, FONT, theme.ink, va="center", ha="right", weight="bold")

    # --- ribbon with years ---
    ry = RIBBON
    c.rect(X0, AXIS_Y - ry / 2, X1 - X0, ry, theme.faint, radius=3)
    for year in range(2017, 2027):
        xa, xb = x_of(date(year, 1, 1)), x_of(date(year + 1, 1, 1))
        if year % 2 == 1:
            c.rect(xa, AXIS_Y - ry / 2, xb - xa, ry, theme.edge, alpha=0.55)
        c.text(xa + 5, AXIS_Y, str(year), 12.5, theme.ink, va="center", weight="bold")

    # --- markers and labels ---
    for above in (True, False):
        group = sorted(
            (it for it in ITEMS if (it.slug in ABOVE) == above), key=lambda it: dates[it.slug]
        )
        xs = [x_of(dates[it.slug]) for it in group]
        widths = [_measure(c, it.label, FONT) for it in group]
        rows = place_labels(xs, widths, N_ROWS)
        assert all(x + 4 + w < WIDTH - 6 for x, w in zip(xs, widths, strict=True)), (
            "label runs off the figure"
        )
        sign = -1 if above else 1
        for it, x, row in zip(group, xs, rows, strict=True):
            color = theme.family[it.family]
            # row 0 is nearest the ribbon: rows count outwards
            ly = AXIS_Y + sign * (ry / 2 + 26 + row * ROW)
            my = AXIS_Y + sign * (ry / 2 + 9)
            c.line([(x, my), (x, ly)], color, lw=1.2, alpha=0.8)
            c.text(x + 5, ly, it.label, FONT, theme.ink, va="center")
            c.marker(x, my, FAMILY_MARKER[it.family], 11, color)

    # --- legend, wrapped onto as many rows as it needs ---
    lx, ly = X0, AXIS_Y + ry / 2 + 30 + N_ROWS * ROW + 20
    for fam in FAMILIES:
        label = FAMILY_LABEL[fam]
        need = 26 + _measure(c, label, FONT)
        if lx + need > WIDTH - X0:
            lx, ly = X0, ly + 28
        c.marker(lx + 6, ly + 9, FAMILY_MARKER[fam], 11, theme.family[fam])
        c.text(lx + 20, ly + 9, label, FONT, theme.ink, va="center")
        lx += need + 24
    c.text(
        X0,
        ly + 34,
        "Colour and marker shape give the family; a label hangs above or below the ribbon, "
        "wherever it fits.",
        FONT,
        theme.muted,
    )
    c.text(
        X0, ly + 56, "Naive top-k has no registry entry, so it has no marker.", FONT, theme.muted
    )
    return c.to_svg()
