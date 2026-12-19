"""Offline tests for ``scripts/verify_kb_dates.py``: ``compare``, name matching and exit codes."""

from __future__ import annotations

import importlib.util
import json
import sys
import urllib.error
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from datetime import date
from pathlib import Path
from typing import Any

import pytest
import yaml

from attnlab.kb.arxiv import ArxivRecord
from attnlab.kb.registry import Entry

_spec = importlib.util.spec_from_file_location(
    "verify_kb_dates", Path(__file__).resolve().parents[2] / "scripts" / "verify_kb_dates.py"
)
assert _spec and _spec.loader
verify = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = verify  # @dataclass looks the module up by name
_spec.loader.exec_module(verify)

TITLE = "Attention Is All You Need"
AUTHORS = ("Ashish Vaswani", "Noam Shazeer", "Niki Parmar")


def make_entry(**over: Any) -> Entry:
    fields: dict[str, Any] = {
        "slug": "transformer",
        "family": "foundation",
        "arxiv_id": "1706.03762",
        "title": TITLE,
        "first_author": "Vaswani",
        "arxiv_v1_date": date(2017, 6, 12),
        "launch_date": date(2017, 6, 12),
        "date_source": "arXiv API",
        "date_verified": True,
        "primary_url": "https://arxiv.org/abs/1706.03762",
        "note_file": "notes/transformer.md",
    }
    return Entry(**{**fields, **over})


def make_record(**over: Any) -> ArxivRecord:
    fields: dict[str, Any] = {
        "arxiv_id": "1706.03762",
        "title": TITLE,
        "v1_date": date(2017, 6, 12),
        "authors": AUTHORS,
    }
    return ArxivRecord(**{**fields, **over})


# --- compare ---------------------------------------------------------------------------------


@pytest.mark.unit
def test_compare_match() -> None:
    row = verify.compare(make_entry(), make_record())
    assert row.status == "OK"
    assert row.problems == [] and row.warnings == []
    assert row.title_ratio == 1.0
    assert row.registry_date == row.api_date == "2017-06-12"


@pytest.mark.unit
def test_compare_date_mismatch() -> None:
    row = verify.compare(make_entry(), make_record(v1_date=date(2017, 6, 13)))
    assert row.status == "FAIL"
    assert row.problems == ["v1 date: registry 2017-06-12 != API 2017-06-13"]
    assert row.api_date == "2017-06-13"


@pytest.mark.unit
def test_compare_title_mismatch() -> None:
    row = verify.compare(make_entry(), make_record(title="Convolutional Sequence to Sequence"))
    assert row.status == "FAIL"
    assert len(row.problems) == 1 and row.problems[0].startswith("title ratio")
    assert row.title_ratio is not None and row.title_ratio < verify.TITLE_THRESHOLD


@pytest.mark.unit
def test_compare_title_ignores_case_and_punctuation() -> None:
    row = verify.compare(make_entry(title="attention is all you need!"), make_record())
    assert row.status == "OK"


@pytest.mark.unit
def test_compare_author_mismatch() -> None:
    row = verify.compare(make_entry(first_author="Hochreiter"), make_record())
    assert row.status == "FAIL"
    assert len(row.problems) == 1 and "'Hochreiter' not in API authors" in row.problems[0]


@pytest.mark.unit
def test_compare_author_not_first_is_only_a_warning() -> None:
    row = verify.compare(make_entry(first_author="Shazeer"), make_record())
    assert row.status == "OK"
    assert row.warnings == ["first_author 'Shazeer' is author #2, not first"]


@pytest.mark.unit
def test_compare_missing_record() -> None:
    row = verify.compare(make_entry(), None)
    assert row.status == "FAIL"
    assert row.api_date == "-" and row.title_ratio is None
    assert row.problems == ["arXiv API returned no record for this id"]


@pytest.mark.unit
def test_compare_short_surname_does_not_match_inside_another_name() -> None:
    """Griffin's first author is Soham De; "De" must not match "Alexander" (substring bug)."""
    record = make_record(authors=("Alexander Smith", "Soham De"))
    row = verify.compare(make_entry(first_author="De"), record)
    assert row.status == "OK"
    assert row.warnings == ["first_author 'De' is author #2, not first"]  # not author #1
    only_alexander = make_record(authors=("Alexander Smith",))
    assert verify.compare(make_entry(first_author="De"), only_alexander).status == "FAIL"


# --- whole-token name matching ------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    ("registry_name", "api_author", "expected"),
    [
        ("De", "Soham De", True),
        ("De", "Alexander Smith", False),
        ("De", "Pedro Delgado", False),
        ("Su", "Jianlin Su", True),
        ("Su", "Susan Zhang", False),
        ("Roziere", "Baptiste Rozière", True),  # accents folded
        ("Rozière", "Baptiste Roziere", True),
        ("DeepSeek-AI", "DeepSeek-AI", True),
        ("Gemma Team", "Gemma Team", True),
        ("Team Gemma", "Gemma Team", False),  # order matters for multi-token names
        ("Alexander", "Alexander Smith", True),
        ("", "Alexander Smith", False),
        ("De", "", False),
    ],
)
def test_name_matches_whole_tokens(registry_name: str, api_author: str, expected: bool) -> None:
    assert verify.name_matches(registry_name, api_author) is expected


# --- main(): exit codes ---------------------------------------------------------------------------


def write_registry(tmp_path: Path, entries: list[dict[str, Any]]) -> Path:
    kb = tmp_path / "knowledge_base"
    (kb / "registry").mkdir(parents=True)
    (kb / "notes").mkdir()
    (kb / "notes" / "transformer.md").write_text("# note\n", encoding="utf-8")
    (kb / "registry" / "era1_test.yaml").write_text(
        yaml.safe_dump(entries, sort_keys=False), encoding="utf-8"
    )
    return kb / "registry"


def yaml_entry(**over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "slug": "transformer",
        "family": "foundation",
        "arxiv_id": "1706.03762",
        "title": TITLE,
        "first_author": "Vaswani",
        "arxiv_v1_date": "2017-06-12",
        "launch_date": "2017-06-12",
        "date_source": "arXiv API",
        "date_verified": True,
        "primary_url": "https://arxiv.org/abs/1706.03762",
        "note_file": "notes/transformer.md",
    }
    return {**base, **over}


def stub_fetch(monkeypatch: pytest.MonkeyPatch, records: dict[str, ArxivRecord]) -> list[list[str]]:
    calls: list[list[str]] = []

    def fake(ids: Iterable[str], **_: Any) -> dict[str, ArxivRecord]:
        calls.append(list(ids))
        return records

    monkeypatch.setattr(verify, "fetch_metadata", fake)
    return calls


@pytest.mark.unit
def test_main_exit_0_when_everything_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    reg = write_registry(tmp_path, [yaml_entry()])
    calls = stub_fetch(monkeypatch, {"1706.03762": make_record()})
    out_json = tmp_path / "out.json"
    assert verify.main(["--registry-dir", str(reg), "--json", str(out_json)]) == 0
    assert calls == [["1706.03762"]]
    assert "1/1 entries match the arXiv API" in capsys.readouterr().out
    rows = json.loads(out_json.read_text(encoding="utf-8"))
    assert [r["status"] for r in rows] == ["OK"]


@pytest.mark.unit
def test_main_exit_1_on_a_date_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    reg = write_registry(tmp_path, [yaml_entry()])
    stub_fetch(monkeypatch, {"1706.03762": make_record(v1_date=date(2017, 6, 13))})
    assert verify.main(["--registry-dir", str(reg)]) == 1
    assert "MISMATCH transformer (1706.03762): v1 date" in capsys.readouterr().out


@pytest.mark.unit
def test_main_exit_1_when_the_api_returns_no_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reg = write_registry(tmp_path, [yaml_entry()])
    stub_fetch(monkeypatch, {})
    assert verify.main(["--registry-dir", str(reg)]) == 1


@pytest.mark.unit
def test_main_exit_1_on_a_registry_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    reg = write_registry(tmp_path, [yaml_entry(family="quantum")])
    calls = stub_fetch(monkeypatch, {})
    assert verify.main(["--registry-dir", str(reg)]) == 1
    assert calls == []  # never reaches the network
    assert "family 'quantum' not in" in capsys.readouterr().err


@pytest.mark.unit
def test_main_offline_does_not_fetch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reg = write_registry(tmp_path, [yaml_entry()])
    calls = stub_fetch(monkeypatch, {})
    assert verify.main(["--registry-dir", str(reg), "--offline"]) == 0
    assert calls == []


@pytest.mark.unit
@pytest.mark.parametrize(
    "error",
    [
        urllib.error.URLError("no route to host"),
        urllib.error.HTTPError("https://export.arxiv.org", 503, "unavailable", None, None),  # type: ignore[arg-type]
        TimeoutError("timed out"),
        ConnectionResetError("reset by peer"),
        ET.ParseError("syntax error: line 1, column 0"),
        ValueError("Invalid isoformat string: 'garbage'"),
    ],
    ids=lambda e: type(e).__name__,
)
def test_main_exit_2_on_any_network_or_parse_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error: Exception,
) -> None:
    reg = write_registry(tmp_path, [yaml_entry()])

    def boom(ids: Iterable[str], **_: Any) -> dict[str, ArxivRecord]:
        raise error

    monkeypatch.setattr(verify, "fetch_metadata", boom)
    assert verify.main(["--registry-dir", str(reg)]) == 2
    assert "could not fetch or parse the arXiv API response" in capsys.readouterr().err
