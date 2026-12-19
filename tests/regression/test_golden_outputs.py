"""Regression: every registered mixer reproduces its committed golden output.

A golden file pins one seeded forward pass of a tiny mixer. It catches silent numerical
drift (a refactor, a dependency bump) that the equivalence tests, which compare a mixer
with a formula and not with its own past, cannot see. Regenerate a golden only in a commit
that explains the numeric change: ``uv run python scripts/make_goldens.py <name>``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch.testing import assert_close

from _kwargs import DEFAULT_GOLDEN_ATOL, GOLDEN_ATOL, MIXER_TEST_KWARGS, build_golden_mixer
from attnlab.attention.registry import mixer_names

pytestmark = pytest.mark.regression

GOLDEN_DIR = Path(__file__).parent / "golden"
MAX_GOLDEN_BYTES = 20 * 1024
REGENERATE = "uv run python scripts/make_goldens.py"


def test_golden_output(mixer_name: str) -> None:
    path = GOLDEN_DIR / f"{mixer_name}.pt"
    if not path.exists():
        pytest.fail(f"no golden file for {mixer_name!r}; run: {REGENERATE} {mixer_name}")
    golden = torch.load(path, weights_only=True)
    assert golden["kwargs"] == MIXER_TEST_KWARGS[mixer_name], (
        f"golden was made with other mixer kwargs; regenerate it with {REGENERATE} {mixer_name}"
    )
    mixer = build_golden_mixer(mixer_name)
    with torch.no_grad():
        out, _ = mixer(golden["input"], golden["positions"], None)
    assert_close(
        out, golden["output"], atol=GOLDEN_ATOL.get(mixer_name, DEFAULT_GOLDEN_ATOL), rtol=0
    )


def test_golden_files_are_small() -> None:
    sizes = {p.name: p.stat().st_size for p in GOLDEN_DIR.glob("*.pt")}
    too_big = {name: size for name, size in sizes.items() if size >= MAX_GOLDEN_BYTES}
    assert not too_big, f"golden files must stay under {MAX_GOLDEN_BYTES} bytes: {too_big}"


def test_every_golden_file_belongs_to_a_registered_mixer() -> None:
    orphans = {p.stem for p in GOLDEN_DIR.glob("*.pt")} - set(mixer_names())
    assert not orphans, f"golden files for mixers that are not registered: {sorted(orphans)}"
