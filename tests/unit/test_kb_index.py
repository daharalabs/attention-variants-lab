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


def test_main_writes_utf8_and_check_detects_staleness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    entries = [_entry("gqa", date(2023, 5, 22), verified=False)]
    out = tmp_path / "knowledge_base" / "README.md"
    out.parent.mkdir()
    monkeypatch.setattr(build_kb_index, "ROOT", tmp_path)
    monkeypatch.setattr(build_kb_index, "OUT", out)
    monkeypatch.setattr(build_kb_index, "load_registry", lambda: entries)

    assert build_kb_index.main(["--check"]) == 1  # missing file counts as stale
    assert build_kb_index.main([]) == 0
    # The header has en dashes and the unverified flag has U+FE0E: explicit UTF-8, not the locale.
    assert out.read_bytes() == build_kb_index.render(entries).encode("utf-8")
    assert "⚠︎".encode() in out.read_bytes()
    assert build_kb_index.main(["--check"]) == 0
    assert "up to date" in capsys.readouterr().out

    out.write_text(out.read_text(encoding="utf-8") + "edited by hand\n", encoding="utf-8")
    assert build_kb_index.main(["--check"]) == 1
