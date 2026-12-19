"""Fetch and parse arXiv metadata (standard library only).

``parse_feed`` takes Atom XML text and is pure, so it can be tested offline; ``fetch_metadata``
wraps the network call and honours arXiv's API etiquette (batches of at most 50 ids, at least
3 seconds between requests).
"""

from __future__ import annotations

import http.client
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

API_URL = "https://export.arxiv.org/api/query"  # http:// 301-redirects here
MAX_BATCH = 50
MIN_DELAY_S = 3.0
USER_AGENT = "attnlab-kb-date-checker (https://github.com/sourav-dhar/attention-variants-lab)"

_NS = {"a": "http://www.w3.org/2005/Atom"}
_VERSION_RE = re.compile(r"v\d+$")
_ABS_PREFIX_RE = re.compile(r"^(?:https?://)?(?:export\.)?arxiv\.org/(?:abs|pdf)/", re.IGNORECASE)


@dataclass(frozen=True)
class ArxivRecord:
    """Metadata for one arXiv paper as returned by the API."""

    arxiv_id: str  # bare id, no version suffix
    title: str  # whitespace-normalised, case preserved
    v1_date: date  # UTC date of ``<published>`` (always version 1)
    authors: tuple[str, ...]

    @property
    def first_author(self) -> str:
        return self.authors[0] if self.authors else ""


def strip_version(arxiv_id: str) -> str:
    """``http://arxiv.org/abs/2104.09864v5`` or ``2104.09864v5`` -> ``2104.09864``."""
    return _VERSION_RE.sub("", _ABS_PREFIX_RE.sub("", arxiv_id.strip()))


def _collapse_ws(text: str) -> str:
    return " ".join(text.split())


def normalise_title(title: str) -> str:
    """Case-, accent-, punctuation- and whitespace-insensitive form of a title for comparison."""
    text = unicodedata.normalize("NFKD", title)
    text = "".join(ch for ch in text if not unicodedata.combining(ch)).casefold()
    text = re.sub(r"[^\w\s]|_", " ", text)
    return _collapse_ws(text)


def normalise_name(name: str) -> str:
    """Same folding as :func:`normalise_title`, for author-name comparison."""
    return normalise_title(name)


def parse_feed(xml_text: str) -> dict[str, ArxivRecord]:
    """Parse an arXiv Atom response into ``{bare_id: ArxivRecord}``.

    Entries that are API error placeholders (``.../api/errors``) are skipped, so an unknown id
    is simply absent from the result.
    """
    root = ET.fromstring(xml_text)
    out: dict[str, ArxivRecord] = {}
    for entry in root.findall("a:entry", _NS):
        id_text = entry.findtext("a:id", default="", namespaces=_NS)
        if "/api/errors" in id_text:
            continue
        published = entry.findtext("a:published", default="", namespaces=_NS).strip()
        title = entry.findtext("a:title", default="", namespaces=_NS)
        if not id_text or not published:
            continue
        authors = tuple(
            _collapse_ws(n.text or "") for n in entry.findall("a:author/a:name", _NS) if n.text
        )
        arxiv_id = strip_version(id_text)
        out[arxiv_id] = ArxivRecord(
            arxiv_id=arxiv_id,
            title=_collapse_ws(title),
            v1_date=date.fromisoformat(published[:10]),
            authors=authors,
        )
    return out


def build_url(ids: Sequence[str]) -> str:
    query = urllib.parse.urlencode({"id_list": ",".join(ids), "max_results": len(ids)}, safe=",")
    return f"{API_URL}?{query}"


def http_get(
    url: str,
    *,
    timeout: float = 60.0,
    retries: int = 3,
    opener: Callable[..., Any] = urllib.request.urlopen,
    sleep: Callable[[float], None] = time.sleep,
) -> str:
    """GET ``url`` as text, retrying 429/5xx and network errors with a growing pause.

    ``opener`` and ``sleep`` are injectable for tests.
    """
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(retries + 1):
        try:
            with opener(req, timeout=timeout) as resp:
                return str(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            retryable = exc.code == 429 or exc.code >= 500
            if not retryable or attempt == retries:
                raise
        except (OSError, http.client.HTTPException):  # URLError, timeouts, resets, short reads
            if attempt == retries:
                raise
        sleep(MIN_DELAY_S * (attempt + 2))
    raise AssertionError("unreachable")  # pragma: no cover


def fetch_metadata(
    ids: Iterable[str],
    *,
    batch_size: int = MAX_BATCH,
    delay: float = MIN_DELAY_S,
    get: Callable[[str], str] = http_get,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, ArxivRecord]:
    """Fetch metadata for many ids, ``batch_size`` (<= 50) per request, ``delay`` s apart.

    Ids are de-duplicated and version-stripped. Ids the API does not return are absent from
    the result. ``get`` and ``sleep`` are injectable for tests.
    """
    if not 1 <= batch_size <= MAX_BATCH:
        raise ValueError(f"batch_size must be in 1..{MAX_BATCH}, got {batch_size}")
    if delay < MIN_DELAY_S:
        raise ValueError(f"delay must be >= {MIN_DELAY_S} s to respect the arXiv API terms")
    unique = list(dict.fromkeys(strip_version(i) for i in ids))
    result: dict[str, ArxivRecord] = {}
    for n, start in enumerate(range(0, len(unique), batch_size)):
        if n:
            sleep(delay)
        batch = unique[start : start + batch_size]
        result.update(parse_feed(get(build_url(batch))))
    return result
