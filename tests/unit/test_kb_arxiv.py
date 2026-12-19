"""Unit tests for ``attnlab.kb.arxiv`` (offline: a saved Atom response, no network)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from attnlab.kb.arxiv import (
    build_url,
    fetch_metadata,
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
