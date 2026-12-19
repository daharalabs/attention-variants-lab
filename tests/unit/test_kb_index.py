"""The generated knowledge-base index lists entries oldest first and flags unverified dates."""

from __future__ import annotations

import importlib.util
from datetime import date
from pathlib import Path

import pytest

from attnlab.kb.registry import Entry

pytestmark = pytest.mark.unit

_spec = importlib.util.spec_from_file_location(
    "build_kb_index", Path(__file__).resolve().parents[2] / "scripts" / "build_kb_index.py"
)
assert _spec and _spec.loader
build_kb_index = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build_kb_index)


def _entry(slug: str, launched: date, verified: bool = True) -> Entry:
    return Entry(
        slug=slug,
        family="kv-cache",
        arxiv_id=None,
        title=slug.upper(),
        first_author="X",
        arxiv_v1_date=None,
        launch_date=launched,
        date_source="test",
        date_verified=verified,
        primary_url="https://example.org",
        note_file=f"notes/{slug}.md",
        mechanism=None,
    )


def test_rows_are_chronological_and_flag_unverified() -> None:
    text = build_kb_index.render(
        [_entry("gqa", date(2023, 5, 22)), _entry("mqa", date(2019, 11, 6), verified=False)]
    )
    assert text.index("2019-11-06") < text.index("2023-05-22")
    assert "2019-11-06 ⚠︎ unverified" in text
    assert "[GQA](notes/gqa.md)" in text  # falls back to the title when mechanism is missing
