"""Generate ``knowledge_base/README.md`` from the registry.

The index is derived data: edit the registry YAML, then run

    uv run python scripts/build_kb_index.py          # rewrite the README
    uv run python scripts/build_kb_index.py --check  # fail if it is stale (CI)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from attnlab.kb.registry import Entry, load_registry

ROOT = Path(__file__).resolve().parents[1]
KB = ROOT / "knowledge_base"
OUT = KB / "README.md"

HEADER = """\
# Knowledge base

Every mechanism in this lab, in the order it first appeared. The table is generated from
[`registry/`](registry/) by `scripts/build_kb_index.py`; do not edit it by hand.

**How dates are checked.** `launch_date` is the earliest public primary source: the arXiv v1
`<published>` date for papers (re-checked against the arXiv API by
`scripts/verify_kb_dates.py`, weekly in CI), otherwise the original post, report or release page
named in `date_source`. Where a mechanism was public before its well-known paper (a blog, a
GitHub release, an announcement), the earlier date wins and the entry says why. A precursor
counts only if it describes the same mechanism (for example, linear scaling of RoPE positions);
related ideas that merely motivate a paper do not override its date. Entries marked **unverified**
have a date that is an upper bound or comes from a single secondary mirror.

**Errata.** Misdatings and misattributions found while building this, including several claims in
the ERA V5 Session 8 course lecture (not public): [2014–2020](registry/era1_ERRATA.md) ·
[2021–2023](registry/era2_ERRATA.md) · [2024–2026](registry/era3_ERRATA.md).

PDFs and extracted text are kept out of git (licences); every entry links to its primary source.
"""  # noqa: RUF001 (en dashes in year ranges are intended)


def _row(e: Entry) -> str:
    date = e.launch_date.isoformat()
    flag = "" if e.date_verified else " ⚠︎ unverified"
    src = f"[arXiv {e.arxiv_id}]({e.primary_url})" if e.arxiv_id else f"[source]({e.primary_url})"
    course = "✓" if e.extra.get("in_course_minimum") else ""
    return (
        f"| {date}{flag} | [{e.mechanism or e.title}]({e.note_file}) | {e.family} | "
        f"{e.first_author} | {src} | {course} |"
    )


def render(entries: list[Entry]) -> str:
    ordered = sorted(entries, key=lambda e: (e.launch_date, e.slug))
    lines = [HEADER, f"**{len(ordered)} entries.** ✓ = in the course's required list.", ""]
    lines += [
        "| Launched | Mechanism | Family | First author | Primary source | Course |",
        "|---|---|---|---|---|---|",
    ]
    lines += [_row(e) for e in ordered]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="exit 1 if README.md is out of date")
    args = ap.parse_args(argv)
    text = render(load_registry())
    if args.check:
        if not OUT.exists() or OUT.read_text(encoding="utf-8") != text:
            print(
                "knowledge_base/README.md is stale; run scripts/build_kb_index.py", file=sys.stderr
            )
            return 1
        print("knowledge_base/README.md is up to date")
        return 0
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
