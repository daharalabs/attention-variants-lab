"""Unit tests for ``attnlab.kb.arxiv`` (offline: a saved Atom response, no network)."""

from __future__ import annotations

import http.client
import urllib.error
from collections.abc import Callable
from datetime import date
from email.message import Message
from pathlib import Path
from typing import Any

import pytest

from attnlab.kb.arxiv import (
    MIN_DELAY_S,
    build_url,
    fetch_metadata,
    http_get,
    normalise_title,
    parse_feed,
    strip_version,
)

FIXTURE = Path(__file__).resolve().parent.parent / "fixtures" / "arxiv_sample.xml"


@pytest.mark.unit
def test_parse_feed_fixture() -> None:
    records = parse_feed(FIXTURE.read_text(encoding="utf-8"))
    assert set(records) == {"1706.03762", "2104.09864"}  # versions stripped
    aiayn = records["1706.03762"]
    assert aiayn.title == "Attention Is All You Need"
    assert aiayn.v1_date == date(2017, 6, 12)
    assert aiayn.first_author == "Ashish Vaswani"
    assert len(aiayn.authors) == 8
    rope = records["2104.09864"]
    assert rope.v1_date == date(2021, 4, 20)
    assert rope.first_author == "Jianlin Su"


@pytest.mark.unit
def test_parse_feed_normalises_title_whitespace_and_skips_errors() -> None:
    xml = """<?xml version='1.0' encoding='UTF-8'?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/api/errors#incorrect_id_format_for_1234</id>
    <title>Error</title><published>2020-01-01T00:00:00Z</published>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/hep-th/9901001v2</id>
    <title>A  long
      title</title>
    <published>1999-01-04T10:00:00Z</published>
    <author><name>Ada  Lovelace</name></author>
  </entry>
</feed>"""
    records = parse_feed(xml)
    assert list(records) == ["hep-th/9901001"]
    assert records["hep-th/9901001"].title == "A long title"
    assert records["hep-th/9901001"].authors == ("Ada Lovelace",)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("raw", "bare"),
    [
        ("2104.09864v5", "2104.09864"),
        ("2104.09864", "2104.09864"),
        ("http://arxiv.org/abs/1706.03762v7", "1706.03762"),
        ("https://arxiv.org/abs/hep-th/9901001v1", "hep-th/9901001"),
    ],
)
def test_strip_version(raw: str, bare: str) -> None:
    assert strip_version(raw) == bare


@pytest.mark.unit
def test_normalise_title_ignores_case_punctuation_whitespace_accents() -> None:
    a = normalise_title("Mamba: Linear-Time  Sequence Modeling\nwith Selective State Spaces")
    b = normalise_title("mamba linear time sequence modeling with selective state spaces")
    assert a == b
    assert normalise_title("Résumé: ÉCOLE") == "resume ecole"


@pytest.mark.unit
def test_fetch_metadata_batches_and_waits() -> None:
    urls: list[str] = []
    sleeps: list[float] = []
    ids = [f"2401.{n:05d}v1" for n in range(120)] + ["2401.00000"]  # one duplicate after strip

    def fake_get(url: str) -> str:
        urls.append(url)
        return FIXTURE.read_text(encoding="utf-8")

    result = fetch_metadata(ids, get=fake_get, sleep=sleeps.append)
    assert len(urls) == 3  # 120 unique ids in batches of 50, 50, 20
    assert sleeps == [3.0, 3.0]  # between requests only, not before the first
    assert urls[0].count(",") == 49 and "max_results=50" in urls[0]
    assert "max_results=20" in urls[2]
    assert set(result) == {"1706.03762", "2104.09864"}


@pytest.mark.unit
def test_fetch_metadata_rejects_aggressive_settings() -> None:
    with pytest.raises(ValueError, match="batch_size"):
        fetch_metadata(["1706.03762"], batch_size=51)
    with pytest.raises(ValueError, match="delay"):
        fetch_metadata(["1706.03762"], delay=1.0)


@pytest.mark.unit
def test_build_url_keeps_commas_literal() -> None:
    assert build_url(["1706.03762", "2104.09864"]).endswith(
        "id_list=1706.03762,2104.09864&max_results=2"
    )


# --- http_get retry path (stubbed opener, no network, no real sleeping) -------------------------


class FakeResponse:
    """Context-manager stand-in for what ``urllib.request.urlopen`` returns."""

    def __init__(self, body: bytes) -> None:
        self._body = body

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def read(self) -> bytes:
        return self._body


def scripted_opener(*outcomes: object) -> tuple[Callable[..., Any], list[Any]]:
    """An opener that raises or returns the given outcomes in order, recording each request."""
    seen: list[Any] = []
    queue = list(outcomes)

    def opener(req: Any, timeout: float) -> FakeResponse:
        seen.append((req, timeout))
        outcome = queue.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        assert isinstance(outcome, FakeResponse)
        return outcome

    return opener, seen


def http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://export.arxiv.org/api/query", code, "x", Message(), None)


@pytest.mark.unit
def test_http_get_succeeds_first_time_and_sends_user_agent() -> None:
    opener, seen = scripted_opener(FakeResponse("héllo".encode()))
    sleeps: list[float] = []
    assert http_get("https://example.org/x", opener=opener, sleep=sleeps.append) == "héllo"
    assert sleeps == []
    req, timeout = seen[0]
    assert req.get_header("User-agent").startswith("attnlab-kb-date-checker")
    assert timeout == 60.0


@pytest.mark.unit
@pytest.mark.parametrize(
    "transient",
    [
        http_error(429),
        http_error(503),
        urllib.error.URLError("temporary failure"),
        TimeoutError("timed out"),
        ConnectionResetError("reset by peer"),
        http.client.IncompleteRead(b"partial"),
    ],
    ids=lambda e: f"{type(e).__name__}-{getattr(e, 'code', '')}",
)
def test_http_get_retries_transient_errors_with_a_growing_pause(transient: Exception) -> None:
    opener, seen = scripted_opener(transient, transient, FakeResponse(b"ok"))
    sleeps: list[float] = []
    assert http_get("https://example.org/x", opener=opener, sleep=sleeps.append) == "ok"
    assert len(seen) == 3
    assert sleeps == [MIN_DELAY_S * 2, MIN_DELAY_S * 3]


@pytest.mark.unit
def test_http_get_does_not_retry_client_errors() -> None:
    opener, seen = scripted_opener(http_error(404), FakeResponse(b"never reached"))
    sleeps: list[float] = []
    with pytest.raises(urllib.error.HTTPError) as info:
        http_get("https://example.org/x", opener=opener, sleep=sleeps.append)
    assert info.value.code == 404
    assert len(seen) == 1 and sleeps == []


@pytest.mark.unit
def test_http_get_gives_up_after_the_retry_budget() -> None:
    opener, seen = scripted_opener(*[http_error(500) for _ in range(3)])
    sleeps: list[float] = []
    with pytest.raises(urllib.error.HTTPError) as info:
        http_get("https://example.org/x", retries=2, opener=opener, sleep=sleeps.append)
    assert info.value.code == 500
    assert len(seen) == 3  # first try plus two retries
    assert len(sleeps) == 2  # no sleep after the final failure


@pytest.mark.unit
def test_http_get_reraises_network_errors_when_retries_are_exhausted() -> None:
    err = urllib.error.URLError("down")
    opener, seen = scripted_opener(err, err)
    with pytest.raises(urllib.error.URLError):
        http_get("https://example.org/x", retries=1, opener=opener, sleep=lambda _: None)
    assert len(seen) == 2
