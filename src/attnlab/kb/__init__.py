"""Knowledge-base tooling: registry loading/validation and arXiv date checking."""

from __future__ import annotations

from attnlab.kb.arxiv import ArxivRecord, normalise_title, parse_feed, strip_version
from attnlab.kb.registry import (
    ALLOWED_FAMILIES,
    Entry,
    RegistryError,
    load_registry,
)

__all__ = [
    "ALLOWED_FAMILIES",
    "ArxivRecord",
    "Entry",
    "RegistryError",
    "load_registry",
    "normalise_title",
    "parse_feed",
    "strip_version",
]
