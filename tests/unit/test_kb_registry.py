"""Unit tests for ``attnlab.kb.registry`` on small synthetic registries in ``tmp_path``."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import pytest
import yaml

from attnlab.kb.registry import RegistryError, load_registry

BASE: dict[str, object] = {
    "slug": "alpha",
    "mechanism": "Alpha attention",
    "family": "foundation",
    "arxiv_id": "1706.03762",
    "title": "Attention Is All You Need",
    "first_author": "Vaswani",
    "arxiv_v1_date": "2017-06-12",
    "launch_date": "2017-06-12",
    "date_source": "arXiv API",
    "date_verified": True,
    "primary_url": "https://arxiv.org/abs/1706.03762",
    "note_file": "notes/alpha.md",
}


def make_kb(tmp_path: Path, files: dict[str, list[dict[str, object]]]) -> Path:
    """Create ``tmp_path/knowledge_base`` with the given registry files and a notes dir."""
    kb = tmp_path / "knowledge_base"
    (kb / "registry").mkdir(parents=True)
    (kb / "notes").mkdir()
    for name, entries in files.items():
        (kb / "registry" / name).write_text(yaml.safe_dump(entries, sort_keys=False))
    for entry in (e for es in files.values() for e in es):
        note = entry.get("note_file")
        if isinstance(note, str) and "missing" not in note:
            (kb / note).write_text("# note\n")
    return kb / "registry"


def entry(**over: object) -> dict[str, object]:
    return {**BASE, **over}


@pytest.mark.unit
def test_valid_registry_loads_typed_records(tmp_path: Path) -> None:
    reg = make_kb(
        tmp_path,
        {
            "era1_a.yaml": [entry(extra_field=1)],
            "era2_b.yaml": [
                entry(
                    slug="beta",
                    arxiv_id=None,
                    arxiv_v1_date=None,
                    launch_date="2020-01-02",
                    note_file="notes/beta.md",
                )
            ],
        },
    )
    entries = load_registry(reg)
    assert [e.slug for e in entries] == ["alpha", "beta"]
    assert entries[0].arxiv_v1_date is not None and entries[0].arxiv_v1_date.year == 2017
    assert entries[0].extra == {"extra_field": 1}
    assert entries[1].arxiv_id is None and entries[1].source_file == "era2_b.yaml"


@pytest.mark.unit
def test_duplicate_slug_across_files(tmp_path: Path) -> None:
    reg = make_kb(tmp_path, {"era1_a.yaml": [entry()], "era2_b.yaml": [entry()]})
    with pytest.raises(
        RegistryError, match=r"duplicate slug 'alpha' \(first seen in era1_a.yaml\)"
    ):
        load_registry(reg)


@pytest.mark.unit
@pytest.mark.parametrize("bad", ["2017-13-45", "12 June 2017", "2017/06/12"])
def test_bad_date_is_rejected(tmp_path: Path, bad: str) -> None:
    reg = make_kb(tmp_path, {"era1_a.yaml": [entry(launch_date=bad)]})
    with pytest.raises(RegistryError, match=r"launch_date: .* is not a YYYY-MM-DD date"):
        load_registry(reg)


@pytest.mark.unit
def test_launch_after_v1_is_rejected(tmp_path: Path) -> None:
    reg = make_kb(tmp_path, {"era1_a.yaml": [entry(launch_date="2017-06-13")]})
    with pytest.raises(RegistryError, match="launch_date 2017-06-13 is after arxiv_v1_date"):
        load_registry(reg)


@pytest.mark.unit
def test_launch_before_v1_is_fine(tmp_path: Path) -> None:
    reg = make_kb(tmp_path, {"era1_a.yaml": [entry(launch_date="2017-06-01")]})
    assert len(load_registry(reg)) == 1


@pytest.mark.unit
def test_missing_note_file(tmp_path: Path) -> None:
    reg = make_kb(tmp_path, {"era1_a.yaml": [entry(note_file="notes/missing.md")]})
    with pytest.raises(RegistryError, match=r"note_file 'notes/missing.md' does not exist"):
        load_registry(reg)


@pytest.mark.unit
def test_missing_field_and_bad_family(tmp_path: Path) -> None:
    broken = entry(family="quantum")
    del broken["title"]
    reg = make_kb(tmp_path, {"era1_a.yaml": [broken, entry(slug="b", family="quantum")]})
    with pytest.raises(RegistryError) as info:
        load_registry(reg)
    msg = str(info.value)
    assert "missing required field(s): title" in msg
    assert "family 'quantum' not in" in msg
    assert len(info.value.errors) == 2  # all problems reported at once


@pytest.mark.unit
def test_arxiv_id_must_be_bare_and_paired_with_date(tmp_path: Path) -> None:
    reg = make_kb(
        tmp_path,
        {"era1_a.yaml": [entry(arxiv_id="1706.03762v7"), entry(slug="b", arxiv_v1_date=None)]},
    )
    with pytest.raises(RegistryError) as info:
        load_registry(reg)
    msg = str(info.value)
    assert "not a bare arXiv id" in msg
    assert "both be set or both be null" in msg


@pytest.mark.unit
def test_empty_registry_dir(tmp_path: Path) -> None:
    (tmp_path / "knowledge_base" / "registry").mkdir(parents=True)
    with pytest.raises(RegistryError, match="no era"):
        load_registry(tmp_path / "knowledge_base" / "registry")


@pytest.mark.unit
def test_bare_yaml_date_values_are_accepted(tmp_path: Path) -> None:
    """An unquoted ``2017-06-12`` is parsed by YAML as ``datetime.date``, not a string."""
    reg = make_kb(
        tmp_path,
        {"era1_a.yaml": [entry(arxiv_v1_date=date(2017, 6, 12), launch_date=date(2017, 6, 11))]},
    )
    text = (reg / "era1_a.yaml").read_text()
    assert "arxiv_v1_date: 2017-06-12\n" in text  # unquoted: really a bare YAML date
    (loaded,) = load_registry(reg)
    assert loaded.arxiv_v1_date == date(2017, 6, 12)
    assert loaded.launch_date == date(2017, 6, 11)


@pytest.mark.unit
def test_yaml_timestamp_is_rejected_as_a_date(tmp_path: Path) -> None:
    """A date with a time of day is a ``datetime`` and must not pass as ``YYYY-MM-DD``."""
    reg = make_kb(tmp_path, {"era1_a.yaml": [entry(launch_date=datetime(2017, 6, 12, 10, 30))]})
    with pytest.raises(RegistryError, match=r"launch_date: .* is not a YYYY-MM-DD date"):
        load_registry(reg)


@pytest.mark.unit
@pytest.mark.parametrize("bad", ["1706.03762\n", "hep-th/9901001\n"])
def test_arxiv_id_with_a_trailing_newline_is_rejected(tmp_path: Path, bad: str) -> None:
    """``$`` would match before a trailing newline; the id pattern must end at ``\\Z``."""
    reg = make_kb(tmp_path, {"era1_a.yaml": [entry(arxiv_id=bad)]})
    with pytest.raises(RegistryError, match="not a bare arXiv id"):
        load_registry(reg)


@pytest.mark.unit
@pytest.mark.parametrize("good", ["1706.03762", "2104.09864", "hep-th/9901001", "cs.LG/0601001"])
def test_arxiv_id_shapes_are_accepted(tmp_path: Path, good: str) -> None:
    reg = make_kb(tmp_path, {"era1_a.yaml": [entry(arxiv_id=good)]})
    assert load_registry(reg)[0].arxiv_id == good
