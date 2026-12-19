#!/usr/bin/env python3
"""Check knowledge-base registry dates, titles and first authors against the arXiv API.

Usage::

    uv run python scripts/verify_kb_dates.py              # validate + fetch + compare
    uv run python scripts/verify_kb_dates.py --offline    # registry validation only
    uv run python scripts/verify_kb_dates.py --json out.json

Exit status: 0 all good, 1 a registry error or any mismatch, 2 the arXiv API was unreachable
or returned something that could not be parsed.
"""

from __future__ import annotations

import argparse
import difflib
import http.client
import json
import sys
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path

from attnlab.kb.arxiv import ArxivRecord, fetch_metadata, normalise_name, normalise_title
from attnlab.kb.registry import Entry, RegistryError, load_registry

TITLE_THRESHOLD = 0.9


@dataclass
class Row:
    slug: str
    arxiv_id: str
    registry_date: str
    api_date: str
    title_ratio: float | None
    status: str  # OK | FAIL
    problems: list[str]
    warnings: list[str]
    registry_title: str
    api_title: str
    registry_first_author: str
    api_authors: list[str]


def name_matches(registry_name: str, api_author: str) -> bool:
    """True if the tokens of ``registry_name`` appear, whole and in order, in ``api_author``.

    Whole tokens, not a substring test: the surname ``De`` must not match ``Alexander``. Both
    sides are folded with :func:`normalise_name` (case, accents, punctuation).
    """
    want = normalise_name(registry_name).split()
    have = normalise_name(api_author).split()
    if not want:
        return False
    return any(have[i : i + len(want)] == want for i in range(len(have) - len(want) + 1))


def compare(entry: Entry, record: ArxivRecord | None) -> Row:
    """Compare one registry entry with its arXiv record (``None`` = not returned by the API)."""
    assert entry.arxiv_id is not None and entry.arxiv_v1_date is not None
    if record is None:
        return Row(
            slug=entry.slug,
            arxiv_id=entry.arxiv_id,
            registry_date=entry.arxiv_v1_date.isoformat(),
            api_date="-",
            title_ratio=None,
            status="FAIL",
            problems=["arXiv API returned no record for this id"],
            warnings=[],
            registry_title=entry.title,
            api_title="",
            registry_first_author=entry.first_author,
            api_authors=[],
        )
    problems: list[str] = []
    warnings: list[str] = []
    if record.v1_date != entry.arxiv_v1_date:
        problems.append(f"v1 date: registry {entry.arxiv_v1_date} != API {record.v1_date}")
    ratio = difflib.SequenceMatcher(
        None, normalise_title(entry.title), normalise_title(record.title)
    ).ratio()
    if ratio < TITLE_THRESHOLD:
        problems.append(f"title ratio {ratio:.2f} < {TITLE_THRESHOLD}: API title {record.title!r}")
    hits = [i for i, a in enumerate(record.authors) if name_matches(entry.first_author, a)]
    if not hits:
        problems.append(f"first_author {entry.first_author!r} not in API authors {record.authors}")
    elif hits[0] != 0:
        warnings.append(f"first_author {entry.first_author!r} is author #{hits[0] + 1}, not first")
    return Row(
        slug=entry.slug,
        arxiv_id=entry.arxiv_id,
        registry_date=entry.arxiv_v1_date.isoformat(),
        api_date=record.v1_date.isoformat(),
        title_ratio=round(ratio, 3),
        status="FAIL" if problems else "OK",
        problems=problems,
        warnings=warnings,
        registry_title=entry.title,
        api_title=record.title,
        registry_first_author=entry.first_author,
        api_authors=list(record.authors),
    )


def print_table(rows: list[Row]) -> None:
    w = max([len(r.slug) for r in rows] + [4])
    print(f"{'slug':<{w}}  {'arxiv_id':<10}  {'registry':<10}  {'api':<10}  {'title':>5}  status")
    for r in rows:
        ratio = "-" if r.title_ratio is None else f"{r.title_ratio:.2f}"
        print(
            f"{r.slug:<{w}}  {r.arxiv_id:<10}  {r.registry_date:<10}  {r.api_date:<10}  "
            f"{ratio:>5}  {r.status}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument(
        "--registry-dir", type=Path, default=None, help="default: knowledge_base/registry"
    )
    parser.add_argument(
        "--offline", action="store_true", help="validate the registry only; no network"
    )
    parser.add_argument(
        "--json", type=Path, default=None, metavar="OUT", help="write results as JSON"
    )
    args = parser.parse_args(argv)

    try:
        entries = load_registry(args.registry_dir)
    except RegistryError as exc:
        print(exc, file=sys.stderr)
        return 1
    with_id = [e for e in entries if e.arxiv_id]
    print(
        f"registry OK: {len(entries)} entries, {len(with_id)} with an arXiv id, "
        f"{len(entries) - len(with_id)} without"
    )
    if args.offline:
        return 0

    try:
        records = fetch_metadata(e.arxiv_id for e in with_id if e.arxiv_id)
    except (OSError, http.client.HTTPException, ET.ParseError, ValueError) as exc:
        # URLError/HTTPError/timeouts are OSErrors; ParseError and ValueError mean a malformed feed.
        print(f"could not fetch or parse the arXiv API response: {exc!r}", file=sys.stderr)
        return 2
    rows = [compare(e, records.get(e.arxiv_id or "")) for e in with_id]
    print()
    print_table(rows)

    failed = [r for r in rows if r.status != "OK"]
    warned = [r for r in rows if r.warnings]
    print(f"\n{len(rows) - len(failed)}/{len(rows)} entries match the arXiv API")
    for r in failed:
        for p in r.problems:
            print(f"MISMATCH {r.slug} ({r.arxiv_id}): {p}")
    for r in warned:
        for p in r.warnings:
            print(f"warning  {r.slug} ({r.arxiv_id}): {p}")
    if args.json:
        args.json.write_text(json.dumps([asdict(r) for r in rows], indent=2), encoding="utf-8")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
