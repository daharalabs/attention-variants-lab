#!/usr/bin/env python3
"""Generate the README figures into ``assets/readme/``.

Usage (from the repository root)::

    make figures                                   # everything, light and dark
    uv run --group figures python scripts/make_figures.py hero
    uv run --group figures python scripts/make_figures.py families --family state

Every figure is drawn from this repository's own code (the mixers and caches in ``attnlab``)
and from the knowledge-base registry, with fixed seeds and sizes, so rerunning it gives
byte-identical files. Each figure is written twice, ``-light`` and ``-dark``, for the
``<picture>`` element in the README. The figures need the ``figures`` dependency group
(matplotlib and pillow); the runtime dependencies are untouched.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))  # makes the sibling package importable

from figures.families import FAMILY_FIGURES  # noqa: E402
from figures.gif import Frame, write_gif  # noqa: E402
from figures.hero import hero_frames  # noqa: E402
from figures.matrix_flow import build_matrix_flow  # noqa: E402
from figures.style import THEMES, Theme  # noqa: E402
from figures.timeline import build_timeline  # noqa: E402

DEFAULT_OUT = ROOT / "assets" / "readme"
MAX_GIF_BYTES = 2 * 1024 * 1024
MAX_SVG_BYTES = 300 * 1024


def _gif(out: Path, name: str, make: Callable[[Theme], list[Frame]]) -> list[Path]:
    paths = []
    for theme in THEMES.values():
        path = out / f"{name}-{theme.name}.gif"
        size = write_gif(make(theme), path)
        if size > MAX_GIF_BYTES:
            raise SystemExit(f"{path} is {size:,} bytes, over the {MAX_GIF_BYTES:,} byte limit")
        paths.append(path)
    return paths


def _svg(out: Path, name: str, make: Callable[[Theme], str]) -> list[Path]:
    paths = []
    out.mkdir(parents=True, exist_ok=True)
    for theme in THEMES.values():
        path = out / f"{name}-{theme.name}.svg"
        path.write_text(make(theme), encoding="utf-8")
        if path.stat().st_size > MAX_SVG_BYTES:
            raise SystemExit(
                f"{path} is {path.stat().st_size:,} bytes, over the {MAX_SVG_BYTES:,} byte limit"
            )
        paths.append(path)
    return paths


def make_hero(out: Path) -> list[Path]:
    return _gif(out, "hero", hero_frames)


def make_timeline(out: Path) -> list[Path]:
    return _svg(out, "timeline", build_timeline)


def make_matrix_flow(out: Path) -> list[Path]:
    return _svg(out, "matrix-flow", build_matrix_flow)


def make_families(out: Path, only: Sequence[str] | None = None) -> list[Path]:
    paths: list[Path] = []
    for name, fn in FAMILY_FIGURES.items():
        if only and name not in only:
            continue
        paths += _gif(out, f"family-{name}", fn)
    return paths


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the README figures.")
    parser.add_argument(
        "figure",
        nargs="?",
        default="all",
        choices=["all", "hero", "timeline", "families", "matrix-flow"],
        help="which figure to build (default: all)",
    )
    parser.add_argument(
        "--family",
        action="append",
        choices=list(FAMILY_FIGURES),
        help="only this family GIF (repeatable)",
    )
    parser.add_argument(
        "--out", type=Path, default=DEFAULT_OUT, help=f"output directory (default: {DEFAULT_OUT})"
    )
    args = parser.parse_args(argv)

    written: list[Path] = []
    if args.figure in ("all", "hero"):
        written += make_hero(args.out)
    if args.figure in ("all", "timeline"):
        written += make_timeline(args.out)
    if args.figure in ("all", "families"):
        written += make_families(args.out, args.family)
    if args.figure in ("all", "matrix-flow"):
        written += make_matrix_flow(args.out)
    for path in written:
        print(
            f"{path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}  "
            f"{path.stat().st_size / 1024:,.0f} KB"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
