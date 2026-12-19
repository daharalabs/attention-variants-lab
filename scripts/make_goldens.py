#!/usr/bin/env python3
"""Write the golden outputs that ``tests/regression/test_golden_outputs.py`` compares against.

Usage::

    uv run python scripts/make_goldens.py mha gqa     # named mixers
    uv run python scripts/make_goldens.py --all       # every registered mixer

Each ``tests/regression/golden/<mixer>.pt`` holds ``{"kwargs", "input", "positions",
"output"}``: one float32 forward pass of the tiny mixer built by
``tests/_kwargs.py::build_golden_mixer`` (seed 1234, RoPE unless the mixer rejects rotary,
then NoPE) on a ``[1, 16, 32]`` input. Regenerate a golden only in a commit that explains
the numeric change; a golden that moves for no stated reason is a bug, not a refresh.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
# conftest cannot be imported from a script, so the shared helpers live in a plain module.
sys.path.insert(0, str(ROOT / "tests"))

import attnlab.attention  # noqa: E402  (imports every mixer module, which registers it)
import attnlab.positional  # noqa: E402,F401  (same, for the positional schemes)
from _kwargs import MIXER_TEST_KWARGS, build_golden_mixer  # noqa: E402
from attnlab.attention.registry import mixer_names  # noqa: E402

GOLDEN_DIR = ROOT / "tests" / "regression" / "golden"
SEQ_LEN = 16


def make_golden(name: str) -> Path:
    mixer = build_golden_mixer(name)
    x = torch.randn(1, SEQ_LEN, mixer.cfg.d_model)  # continues the seed set by the builder
    positions = torch.arange(SEQ_LEN)
    with torch.no_grad():
        output, _ = mixer(x, positions, None)
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    path = GOLDEN_DIR / f"{name}.pt"
    torch.save(
        {
            "kwargs": dict(MIXER_TEST_KWARGS[name]),
            "input": x,
            "positions": positions,
            "output": output,
        },
        path,
    )
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("names", nargs="*", help="mixer names to regenerate")
    parser.add_argument("--all", action="store_true", help="regenerate every registered mixer")
    args = parser.parse_args()
    names = mixer_names() if args.all else args.names
    if not names:
        parser.error("name at least one mixer, or pass --all")
    unknown = sorted(set(names) - set(mixer_names()))
    if unknown:
        parser.error(f"unknown mixers {unknown}; registered: {mixer_names()}")
    for name in names:
        path = make_golden(name)
        print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
