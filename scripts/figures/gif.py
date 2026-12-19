"""Writing GIFs: one shared palette per animation, no dithering, no timestamps."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass
class Frame:
    """One RGB frame and how long it stays on screen."""

    image: Image.Image
    duration_ms: int


def quantise(frames: list[Frame], colors: int = 256) -> list[Image.Image]:
    """Map every frame onto one palette built from all of them.

    A shared palette keeps the colours steady between frames and lets Pillow store only the
    pixels that change. No dithering, so flat areas stay flat and the files stay small. The
    palette is learned from every frame (thinned with nearest-neighbour so exact colours
    survive), because a colour that appears in only a few frames, such as the one family that
    shows up in the last stop of an animation, would otherwise be mapped to a grey.
    """
    budget = 6_000_000  # pixels fed to the quantiser
    w, h = frames[0].image.size
    thin = max(1, int(((w * h * len(frames)) / budget) ** 0.5 + 0.999))
    tiles = [np.asarray(f.image)[::thin, ::thin] for f in frames]
    mosaic = Image.fromarray(np.concatenate(tiles, axis=0), "RGB")
    palette_image = mosaic.quantize(
        colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
    )
    return [f.image.quantize(palette=palette_image, dither=Image.Dither.NONE) for f in frames]


def write_gif(frames: list[Frame], path: Path, colors: int = 256) -> int:
    """Save ``frames`` as a looping GIF at ``path``; returns the file size in bytes."""
    images = quantise(frames, colors)
    path.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(
        path,
        save_all=True,
        append_images=images[1:],
        duration=[f.duration_ms for f in frames],
        loop=0,
        optimize=False,
        disposal=1,
    )
    return path.stat().st_size
