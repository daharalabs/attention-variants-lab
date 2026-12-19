"""Unit tests for scripts/release_notes.py (changelog section extraction)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "release_notes.py"

CHANGELOG = """\
# Changelog

## [Unreleased]

### Added
- Something upcoming.

## [0.2.0] - 2027-01-02

### Added
- Second feature.

## [0.1.0] - 2026-12-19

### Added
- First feature.

[Unreleased]: https://example.com/compare/v0.2.0...HEAD
[0.1.0]: https://example.com/releases/v0.1.0
"""


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("release_notes", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.unit
def test_extracts_middle_section_without_neighbours() -> None:
    body = _load().extract_section(CHANGELOG, "v0.2.0")
    assert "Second feature." in body
    assert "First feature." not in body
    assert "Something upcoming." not in body


@pytest.mark.unit
def test_last_section_drops_link_references() -> None:
    body = _load().extract_section(CHANGELOG, "0.1.0")
    assert body.endswith("- First feature.")
    assert "https://example.com" not in body


@pytest.mark.unit
def test_missing_version_raises() -> None:
    with pytest.raises(ValueError, match=r"no '## \[9.9.9\]'"):
        _load().extract_section(CHANGELOG, "v9.9.9")


@pytest.mark.unit
def test_empty_section_raises() -> None:
    with pytest.raises(ValueError, match="empty"):
        _load().extract_section("## [1.0.0] - 2027-01-01\n\n## [0.9.0]\n- x\n", "1.0.0")


@pytest.mark.unit
def test_undated_heading_keeps_first_body_line() -> None:
    body = _load().extract_section("## [0.1.0]\n### Added\n- a\n", "v0.1.0")
    assert body == "### Added\n- a"


@pytest.mark.unit
def test_undated_heading_with_single_line_body_is_accepted() -> None:
    assert _load().extract_section("## [0.1.0]\n- only\n", "0.1.0") == "- only"


@pytest.mark.unit
def test_prerelease_heading_is_not_matched_by_release_version() -> None:
    with pytest.raises(ValueError, match="no '## "):
        _load().extract_section("## [0.1.0-rc1]\n- x\n", "0.1.0")


@pytest.mark.unit
def test_repository_changelog_has_unreleased_section() -> None:
    changelog = (SCRIPT.parents[1] / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "## [Unreleased]" in changelog
