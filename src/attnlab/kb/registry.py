"""Load and validate the knowledge-base registry (``knowledge_base/registry/era*.yaml``).

Everything here is pure: it reads local files only and never touches the network.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path
from typing import Any

import yaml

ALLOWED_FAMILIES = frozenset(
    {
        "foundation",
        "exact-softmax",
        "positional",
        "kv-cache",
        "sparse",
        "linear",
        "recurrent-state",
        "kernel",
        "hybrid",
    }
)

#: Fields every entry must carry (``arxiv_id`` and ``arxiv_v1_date`` may be ``null``).
REQUIRED_FIELDS = (
    "slug",
    "family",
    "arxiv_id",
    "title",
    "first_author",
    "arxiv_v1_date",
    "launch_date",
    "date_source",
    "date_verified",
    "primary_url",
    "note_file",
)

#: New-style (``2104.09864``) or old-style (``hep-th/9901001``) arXiv identifier, no version.
ARXIV_ID_RE = re.compile(r"^(?:\d{4}\.\d{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/\d{7})\Z")

_KNOWN_FIELDS = frozenset(REQUIRED_FIELDS) | {"mechanism"}


class RegistryError(ValueError):
    """Raised when the registry fails validation; the message lists every problem found."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__(
            f"{len(errors)} registry validation error(s):\n  - " + "\n  - ".join(errors)
        )


@dataclass(frozen=True)
class Entry:
    """One registry row. Unknown extra YAML fields are kept verbatim in ``extra``."""

    slug: str
    family: str
    arxiv_id: str | None
    title: str
    first_author: str
    arxiv_v1_date: date | None
    launch_date: date
    date_source: str
    date_verified: bool
    primary_url: str
    note_file: str
    mechanism: str | None = None
    source_file: str = ""
    extra: Mapping[str, Any] = field(default_factory=dict)


def default_registry_dir() -> Path:
    """``<repo>/knowledge_base/registry`` for a source checkout of this package."""
    return Path(__file__).resolve().parents[3] / "knowledge_base" / "registry"


def _parse_date(value: object) -> date | None:
    """Return ``value`` as a date; raise ``ValueError`` if it is not YYYY-MM-DD."""
    if value is None:
        return None
    if isinstance(value, date) and not hasattr(value, "hour"):
        return value
    if isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        try:
            return date.fromisoformat(value)
        except ValueError:
            pass  # e.g. month 13; fall through to the uniform message
    raise ValueError(f"{value!r} is not a YYYY-MM-DD date")


def _entry_from_mapping(
    raw: Mapping[str, Any], where: str, errors: list[str], knowledge_base_dir: Path
) -> Entry | None:
    """Validate one raw mapping, appending problems to ``errors``; ``None`` if unusable."""
    n_before = len(errors)
    missing = [k for k in REQUIRED_FIELDS if k not in raw]
    if missing:
        errors.append(f"{where}: missing required field(s): {', '.join(missing)}")
        return None

    for key in (
        "slug",
        "family",
        "title",
        "first_author",
        "date_source",
        "primary_url",
        "note_file",
    ):
        if not isinstance(raw[key], str) or not raw[key].strip():
            errors.append(f"{where}: {key} must be a non-empty string, got {raw[key]!r}")
    if not isinstance(raw["date_verified"], bool):
        errors.append(f"{where}: date_verified must be true/false, got {raw['date_verified']!r}")

    arxiv_id = raw["arxiv_id"]
    if arxiv_id is not None and not (isinstance(arxiv_id, str) and ARXIV_ID_RE.match(arxiv_id)):
        errors.append(f"{where}: arxiv_id {arxiv_id!r} is not a bare arXiv id (no version suffix)")

    dates: dict[str, date | None] = {}
    for key in ("arxiv_v1_date", "launch_date"):
        try:
            dates[key] = _parse_date(raw[key])
        except ValueError as exc:
            errors.append(f"{where}: {key}: {exc}")
            dates[key] = None
    v1, launch = dates["arxiv_v1_date"], dates["launch_date"]
    if raw["launch_date"] is None:
        errors.append(f"{where}: launch_date must not be null")
    if (arxiv_id is None) != (raw["arxiv_v1_date"] is None):
        errors.append(f"{where}: arxiv_id and arxiv_v1_date must both be set or both be null")
    if v1 and launch and launch > v1:
        errors.append(f"{where}: launch_date {launch} is after arxiv_v1_date {v1}")

    family = raw["family"]
    if isinstance(family, str) and family not in ALLOWED_FAMILIES:
        errors.append(
            f"{where}: family {family!r} not in {{{', '.join(sorted(ALLOWED_FAMILIES))}}}"
        )

    note_file = raw["note_file"]
    if isinstance(note_file, str) and note_file and not (knowledge_base_dir / note_file).is_file():
        errors.append(f"{where}: note_file {note_file!r} does not exist under {knowledge_base_dir}")

    if len(errors) > n_before or launch is None:
        return None
    return Entry(
        slug=raw["slug"],
        family=raw["family"],
        arxiv_id=arxiv_id,
        title=raw["title"],
        first_author=raw["first_author"],
        arxiv_v1_date=v1,
        launch_date=launch,
        date_source=raw["date_source"],
        date_verified=raw["date_verified"],
        primary_url=raw["primary_url"],
        note_file=raw["note_file"],
        mechanism=raw.get("mechanism"),
        extra={k: v for k, v in raw.items() if k not in _KNOWN_FIELDS},
    )


def load_registry(registry_dir: Path | None = None) -> list[Entry]:
    """Load every ``era*.yaml`` under ``registry_dir`` and validate it.

    ``note_file`` paths resolve relative to the parent of ``registry_dir`` (``knowledge_base/``).
    Raises ``RegistryError`` listing *all* problems (duplicate slugs across files included).
    """
    registry_dir = registry_dir or default_registry_dir()
    kb_dir = registry_dir.parent
    files = sorted(registry_dir.glob("era*.yaml"))
    errors: list[str] = []
    if not files:
        raise RegistryError([f"no era*.yaml files found in {registry_dir}"])

    entries: list[Entry] = []
    seen: dict[str, str] = {}
    for path in files:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            errors.append(f"{path.name}: top level must be a YAML list of entries")
            continue
        for i, raw in enumerate(data):
            slug = raw.get("slug") if isinstance(raw, dict) else None
            where = f"{path.name}[{i}]" + (f" ({slug})" if isinstance(slug, str) else "")
            if not isinstance(raw, dict):
                errors.append(f"{where}: entry must be a mapping")
                continue
            if isinstance(slug, str):
                if slug in seen:
                    errors.append(f"{where}: duplicate slug {slug!r} (first seen in {seen[slug]})")
                else:
                    seen[slug] = path.name
            entry = _entry_from_mapping(raw, where, errors, kb_dir)
            if entry is not None:
                entries.append(replace(entry, source_file=path.name))
    if errors:
        raise RegistryError(errors)
    return entries
