"""A pixel-coordinate drawing surface on top of matplotlib.

``Canvas(width, height, theme)`` gives an axes whose units are pixels of a ``width x height``
picture, origin top-left. Sizes passed in are "base pixels" of the design size, so a figure
drawn for 800 px can be rendered at any other width unchanged.
"""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
from matplotlib.patheffects import withStroke
from PIL import Image

from .style import FONT_MONO, Theme, figure_to_image, figure_to_svg, new_figure

DPI = 100


class Canvas:
    """One figure in pixel units; ``s`` scales base pixels to real pixels."""

    def __init__(self, width: int, height: int, theme: Theme, base_width: int = 800) -> None:
        self.width, self.height, self.theme = width, height, theme
        self.s = width / base_width
        self.fig: Figure = new_figure(width, height, theme, DPI)
        self.ax: Axes = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set_xlim(0, width)
        self.ax.set_ylim(height, 0)
        self.ax.axis("off")

    # --- primitives (all coordinates in base pixels) ------------------------------------------

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: str | None,
        *,
        edge: str | None = None,
        lw: float = 1.0,
        alpha: float = 1.0,
        radius: float = 0.0,
        z: float = 2,
    ) -> None:
        s = self.s
        kw: dict[str, Any] = {
            "facecolor": fill if fill else "none",
            "edgecolor": edge if edge else "none",
            "linewidth": lw * s * 0.72,
            "alpha": alpha,
            "zorder": z,
        }
        if radius:
            self.ax.add_patch(
                FancyBboxPatch(
                    (x * s, y * s),
                    w * s,
                    h * s,
                    boxstyle=f"round,pad=0,rounding_size={radius * s}",
                    **kw,
                )
            )
        else:
            self.ax.add_patch(Rectangle((x * s, y * s), w * s, h * s, **kw))

    def text(
        self,
        x: float,
        y: float,
        s_: str,
        size: float = 12,
        color: str | None = None,
        *,
        ha: str = "left",
        va: str = "top",
        weight: str = "normal",
        alpha: float = 1.0,
        mono: bool = False,
        rotation: float = 0,
        z: float = 5,
        linespacing: float = 1.3,
        halo: bool = False,
    ) -> Any:
        if alpha <= 0.01:
            return None
        kw: dict[str, Any] = {}
        if mono:
            kw["family"] = FONT_MONO
        t = self.ax.text(
            x * self.s,
            y * self.s,
            s_,
            fontsize=size * self.s * 72 / DPI,
            color=color or self.theme.ink,
            ha=ha,
            va=va,
            fontweight=weight,
            alpha=alpha,
            rotation=rotation,
            zorder=z,
            linespacing=linespacing,
            **kw,
        )
        if halo:
            t.set_path_effects([withStroke(linewidth=3.2 * self.s, foreground=self.theme.bg)])
        return t

    def line(
        self,
        pts: list[tuple[float, float]],
        color: str,
        *,
        lw: float = 1.0,
        alpha: float = 1.0,
        dash: tuple[float, float] | None = None,
        z: float = 3,
    ) -> None:
        s = self.s
        xs, ys = [p[0] * s for p in pts], [p[1] * s for p in pts]
        (ln,) = self.ax.plot(
            xs,
            ys,
            color=color,
            linewidth=lw * s * 0.72,
            alpha=alpha,
            zorder=z,
            solid_capstyle="round",
        )
        if dash:
            ln.set_dashes([dash[0] * lw, dash[1] * lw])

    def arrow(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        color: str,
        *,
        lw: float = 1.4,
        head: float = 6.0,
        alpha: float = 1.0,
        z: float = 4,
    ) -> None:
        """A line from ``(x0, y0)`` to ``(x1, y1)`` ending in a filled triangular head."""
        import math

        s = self.s
        ang = math.atan2(y1 - y0, x1 - x0)
        bx, by = x1 - head * math.cos(ang), y1 - head * math.sin(ang)
        self.line([(x0, y0), (bx, by)], color, lw=lw, alpha=alpha, z=z)
        px, py = -math.sin(ang), math.cos(ang)
        tri = [
            (x1 * s, y1 * s),
            ((bx + px * head * 0.5) * s, (by + py * head * 0.5) * s),
            ((bx - px * head * 0.5) * s, (by - py * head * 0.5) * s),
        ]
        self.ax.add_patch(
            Polygon(tri, closed=True, facecolor=color, edgecolor="none", alpha=alpha, zorder=z)
        )

    def cells(self, x: float, y: float, cell: float, colors: list[list[str]]) -> None:
        """A grid of equal square cells in one collection (far smaller in SVG than one patch each).

        ``colors[i][j]`` is the fill of the cell in row ``i``, column ``j``; thin
        background-coloured edges make the gaps between cells.
        """
        import numpy as np
        from matplotlib.colors import to_rgba

        rows, cols = len(colors), len(colors[0])
        s = self.s
        xs = (x + cell * np.arange(cols + 1)) * s
        ys = (y + cell * np.arange(rows + 1)) * s
        rgba = np.array([[to_rgba(col) for col in row] for row in colors])
        mesh = self.ax.pcolormesh(
            xs,
            ys,
            np.zeros((rows, cols)),
            edgecolors=self.theme.bg,
            linewidth=0.9 * s * 0.72,
            zorder=2,
        )
        mesh.set_facecolor(rgba.reshape(-1, 4))  # type: ignore[arg-type]
        mesh.set_array(None)

    def marker(
        self, x: float, y: float, shape: str, size: float, color: str, alpha: float = 1.0
    ) -> None:
        self.ax.plot(
            [x * self.s],
            [y * self.s],
            marker=shape,
            markersize=size * self.s * 0.72,
            color=color,
            alpha=alpha,
            markeredgewidth=0,
            linestyle="none",
            zorder=5,
        )

    def image(self, arr: Any, x: float, y: float) -> None:
        h, w = arr.shape[:2]
        s = self.s
        self.ax.imshow(
            arr, extent=(x * s, x * s + w, y * s + h, y * s), interpolation="nearest", zorder=1
        )
        self.ax.set_xlim(0, self.width)
        self.ax.set_ylim(self.height, 0)

    # --- output --------------------------------------------------------------------------------

    def to_image(self) -> Image.Image:
        img = figure_to_image(self.fig)
        plt.close(self.fig)
        return img

    def to_svg(self) -> str:
        return figure_to_svg(self.fig)
