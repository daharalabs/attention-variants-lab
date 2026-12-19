"""One shared look for every README figure: palette, fonts and deterministic rendering.

Two themes (GitHub's light and dark canvas colours), five family colours that stay apart for
the common kinds of colour-vision deficiency, and DejaVu Sans, which ships with matplotlib so
the text renders the same on Linux and macOS. SVG text is converted to paths so a figure looks
the same where DejaVu Sans is not installed.
"""

from __future__ import annotations

import io
import re
from collections.abc import Iterable
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from PIL import Image

FONT = "DejaVu Sans"
FONT_MONO = "DejaVu Sans Mono"

#: Family keys in the order the README presents them.
FAMILIES = ("softmax", "restricted", "sparse", "state", "positional")

FAMILY_LABEL = {
    "softmax": "Softmax, every key",
    "restricted": "Restricted reads, fixed pattern",
    "sparse": "Restricted reads, chosen by content",
    "state": "Fixed-size state",
    "positional": "Positional scheme",
}

#: Marker shape per family, so colour is never the only cue.
FAMILY_MARKER = {
    "softmax": "o",
    "restricted": "s",
    "sparse": "D",
    "state": "^",
    "positional": "h",
}

#: Which family each registered mixer belongs to (the grouping used by the README tables).
MIXER_FAMILY = {
    "mha": "softmax",
    "gqa": "softmax",
    "mqa": "softmax",
    "mla": "softmax",
    "gated_attention": "softmax",
    "diff": "softmax",
    "sliding_window": "restricted",
    "sliding_window_sink": "restricted",
    "streaming_sink": "restricted",
    "sparse_strided": "restricted",
    "sparse_fixed": "restricted",
    "topk": "sparse",
    "moba": "sparse",
    "dsa": "sparse",
    "nsa": "sparse",
    "csa": "sparse",
    "linear": "state",
    "gla": "state",
    "deltanet": "state",
    "gated_deltanet": "state",
    "kda": "state",
}


@dataclass(frozen=True)
class Theme:
    """Colours of one rendering of a figure."""

    name: str
    bg: str
    ink: str
    muted: str  # secondary text
    faint: str  # gridlines, empty cells
    panel: str  # card background, slightly off the page colour
    edge: str  # card and box outlines
    family: dict[str, str]


LIGHT = Theme(
    name="light",
    bg="#ffffff",
    ink="#1f2328",
    muted="#59636e",
    faint="#e6eaef",
    panel="#f6f8fa",
    edge="#d1d9e0",
    family={
        "softmax": "#0550ae",
        "restricted": "#d4570b",
        "sparse": "#a475f9",
        "state": "#2da44e",
        "positional": "#1b7c83",
    },
)

DARK = Theme(
    name="dark",
    bg="#0d1117",
    ink="#e6edf3",
    muted="#9198a1",
    faint="#21262d",
    panel="#151b23",
    edge="#3d444d",
    family={
        "softmax": "#4493f8",
        "restricted": "#db6d28",
        "sparse": "#d2a8ff",
        "state": "#3fb950",
        "positional": "#76e3ea",
    },
)

THEMES = {"light": LIGHT, "dark": DARK}


def configure_matplotlib() -> None:
    """Deterministic, self-contained output: fixed font, text as paths, fixed SVG ids."""
    plt.rcParams.update(
        {
            "font.family": FONT,
            "font.sans-serif": [FONT],
            "svg.fonttype": "path",
            "svg.hashsalt": "attention-variants-lab",
            "axes.unicode_minus": False,
            "figure.max_open_warning": 0,
        }
    )


configure_matplotlib()


# --- colour helpers --------------------------------------------------------------------------


def hex_to_rgb(color: str) -> tuple[float, float, float]:
    """``"#rrggbb"`` to floats in ``[0, 1]``."""
    c = color.lstrip("#")
    return (int(c[0:2], 16) / 255, int(c[2:4], 16) / 255, int(c[4:6], 16) / 255)


def rgb_to_hex(rgb: Iterable[float]) -> str:
    r, g, b = (max(0, min(255, round(v * 255))) for v in rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


def mix(a: str, b: str, t: float) -> str:
    """Linear mix: ``t = 0`` is ``a``, ``t = 1`` is ``b`` (in sRGB, which is fine for tints)."""
    ra, rb = np.array(hex_to_rgb(a)), np.array(hex_to_rgb(b))
    return rgb_to_hex(ra + (rb - ra) * t)


def tint(color: str, theme: Theme, amount: float) -> str:
    """``color`` faded towards the page background; ``amount`` 1 keeps it, 0 is the page."""
    return mix(theme.bg, color, amount)


# Machado, Oliveira and Fernandes (2009), severity 1.0, applied to linear RGB.
_CVD = {
    "protanopia": np.array(
        [
            [0.152286, 1.052583, -0.204868],
            [0.114503, 0.786281, 0.099216],
            [-0.003882, -0.048116, 1.051998],
        ]
    ),
    "deuteranopia": np.array(
        [
            [0.367322, 0.860646, -0.227968],
            [0.280085, 0.672501, 0.047413],
            [-0.011820, 0.042940, 0.968881],
        ]
    ),
    "tritanopia": np.array(
        [
            [1.255528, -0.076749, -0.178779],
            [-0.078411, 0.930809, 0.147602],
            [0.004733, 0.691367, 0.303900],
        ]
    ),
}


def _srgb_to_linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def _to_lab(rgb: np.ndarray) -> np.ndarray:
    lin = _srgb_to_linear(rgb)
    m = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ]
    )
    xyz = (m @ lin) / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def simulate(color: str, kind: str) -> np.ndarray:
    """sRGB triple of ``color`` as seen with the colour-vision deficiency ``kind``."""
    lin = _srgb_to_linear(np.array(hex_to_rgb(color)))
    return _linear_to_srgb(_CVD[kind] @ lin)


def min_pair_delta_e(colors: dict[str, str]) -> dict[str, tuple[float, tuple[str, str]]]:
    """Per vision type, the smallest CIE76 colour difference between two of ``colors``.

    Normal vision is reported as ``"normal"``. About 10 is a noticeable difference; the
    figures also vary marker shape and label every colour directly, so a pair that sits close
    under one deficiency is never the only thing telling two families apart.
    """
    out: dict[str, tuple[float, tuple[str, str]]] = {}
    for kind in ("normal", *_CVD):
        labs = {
            k: _to_lab(np.array(hex_to_rgb(v)) if kind == "normal" else simulate(v, kind))
            for k, v in colors.items()
        }
        best: tuple[float, tuple[str, str]] = (float("inf"), ("", ""))
        keys = list(labs)
        for i, a in enumerate(keys):
            for b in keys[i + 1 :]:
                d = float(np.linalg.norm(labs[a] - labs[b]))
                if d < best[0]:
                    best = (d, (a, b))
        out[kind] = best
    return out


# --- figure plumbing -------------------------------------------------------------------------


def new_figure(width_px: int, height_px: int, theme: Theme, dpi: int = 100) -> Figure:
    """A blank figure of an exact pixel size on the theme's page colour."""
    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi, facecolor=theme.bg)
    return fig


def figure_to_image(fig: Figure) -> Image.Image:
    """Rasterise a figure to an RGB PIL image at its exact pixel size."""
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())  # type: ignore[attr-defined]
    return Image.fromarray(buf[..., :3].copy(), "RGB")


def minify_svg(svg: str) -> str:
    """Strip what a browser does not need: comments, metadata, unused ids and line breaks.

    Matplotlib writes a comment and an ``id`` for every glyph, patch and text group; on a figure
    with a thousand glyphs that is a third of the file. The result renders identically.
    """
    svg = re.sub(r"<\?xml.*?\?>|<!DOCTYPE.*?>", "", svg, flags=re.S)
    svg = re.sub(r"<!--.*?-->", "", svg, flags=re.S)
    svg = re.sub(r"<metadata>.*?</metadata>", "", svg, flags=re.S)
    used = set(re.findall(r"#([\w.\-]+)", svg))
    svg = re.sub(r' id="([\w.\-]+)"', lambda m: m.group(0) if m.group(1) in used else "", svg)
    svg = re.sub(r"\s*\n\s*", " ", svg)
    svg = re.sub(r"> <", "><", svg)
    return svg.strip()


def figure_to_svg(fig: Figure) -> str:
    """The figure as a minified SVG string with no date metadata (reruns are byte-identical)."""
    buf = io.StringIO()
    fig.savefig(
        buf, format="svg", metadata={"Date": None, "Creator": None}, facecolor=fig.get_facecolor()
    )
    plt.close(fig)
    return minify_svg(buf.getvalue())
