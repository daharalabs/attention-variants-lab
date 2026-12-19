"""Print the CHANGELOG.md section for a version, for use as GitHub Release notes.

Usage:
    python scripts/release_notes.py v0.1.0 [CHANGELOG.md]

Exits non-zero if the section is missing or empty, so a release cannot go out
without release notes.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path


def extract_section(changelog: str, version: str) -> str:
    """Return the body under ``## [version]`` up to the next ``## `` heading."""
    version = version.removeprefix("v")
    heading = re.compile(rf"^## \[{re.escape(version)}\](?:\s|$)", re.MULTILINE)
    match = heading.search(changelog)
    if match is None:
        raise ValueError(f"no '## [{version}]' section found in changelog")
    rest = changelog[match.end() :]
    # Drop the remainder of the heading line (for example " - 2026-12-19").
    rest = rest.split("\n", 1)[1] if "\n" in rest else ""
    next_heading = re.search(r"^## ", rest, re.MULTILINE)
    body = rest[: next_heading.start()] if next_heading else rest
    # Link reference definitions at the bottom belong to the file, not the section.
    body = re.sub(r"^\[[^\]]+\]:\s+\S+\s*$", "", body, flags=re.MULTILINE).strip()
    if not body:
        raise ValueError(f"section '## [{version}]' is empty")
    return body


def main(argv: list[str]) -> int:
    if len(argv) not in (2, 3):
        print(__doc__, file=sys.stderr)
        return 2
    path = Path(argv[2]) if len(argv) == 3 else Path("CHANGELOG.md")
    try:
        print(extract_section(path.read_text(encoding="utf-8"), argv[1]))
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
