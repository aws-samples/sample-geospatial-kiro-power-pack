"""Opt-in LIVE checks of paging, filters, sorting and summaries on Earth Search.

Skipped unless ``RUN_LIVE_STAC=1``. Calls only Earth Search
(:data:`~geo_stac.search.DEFAULT_STAC_API_URL`), anonymously, so it can run
without the other catalogs ``test_stac_live.py`` needs::

    RUN_LIVE_STAC=1 python -m pytest \
      packages/geo-stac/tests/test_stac_earth_search_live.py -q -s

Each check prints its counts, request pages and sizes so the output can be
quoted. Match counts are live data (291 for the draft's search and 48 for June
2024 on 2026-12-09), so the assertions compare against the catalog's own
``numberMatched`` rather than pinning them.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import pytest

from geo_common.errors import ValidationError
from geo_common.http import HttpClient
from geo_common.runtime import tool_result_to_text
from geo_stac.search import (
    DEFAULT_STAC_API_URL,
    PAGE_SIZE_MAX,
    stac_search,
    stac_search_multi,
)
from geo_stac.server import GeoStacServer

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_LIVE_STAC") != "1",
    reason="set RUN_LIVE_STAC=1 to run live Earth Search checks",
)

BBOX = (-105.1, 39.6, -104.8, 39.9)
SEASON = ("2024-04-01T00:00:00Z", "2024-09-30T23:59:59Z")
JUNE = ("2024-06-01T00:00:00Z", "2024-06-30T23:59:59Z")
COLLECTIONS = ["sentinel-2-l2a"]


class CountingClient(HttpClient):
    """An :class:`HttpClient` that records each logical request and its page."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: List[Dict[str, Any]] = []

    async def request(self, method: str, url: str, **kwargs: Any):  # type: ignore[override]
        response = await super().request(method, url, **kwargs)
        body = kwargs.get("json") or {}
        entry: Dict[str, Any] = {
            "method": method,
            "status": response.status_code,
            "limit": body.get("limit"),
        }
        try:
            payload = response.json()
        except Exception:  # noqa: BLE001 - non-JSON error body
            payload = {}
        if isinstance(payload, dict):
            entry["matched"] = payload.get("numberMatched")
            entry["returned"] = payload.get("numberReturned")
        self.calls.append(entry)
        return response

    def matched(self) -> Optional[int]:
        return self.calls[0].get("matched") if self.calls else None


async def _search(datetime_range, **kwargs: Any):
    client = CountingClient()
    try:
        items = await stac_search(
            bbox=BBOX,
            datetime_range=datetime_range,
            collections=COLLECTIONS,
            http=client,
            api_url=DEFAULT_STAC_API_URL,
            **kwargs,
        )
    finally:
        await client.aclose()
    return items, client


def _pages(client: CountingClient) -> str:
    return ", ".join(
        "%s limit=%s -> %s returned=%s" % (c["method"], c["limit"], c["status"], c["returned"])
        for c in client.calls
    )


async def test_l1_limit_500_returns_all_matched() -> None:
    items, client = await _search(SEASON, limit=500)
    print("\nL1 limit=500: items=%d numberMatched=%s requests=%d [%s]"
          % (len(items), client.matched(), len(client.calls), _pages(client)))
    assert len(items) == client.matched()
    assert len({i.id for i in items}) == len(items)
    assert all(c["status"] == 200 for c in client.calls)
    assert all(c["limit"] <= PAGE_SIZE_MAX for c in client.calls)


async def test_l2_default_limit_one_page() -> None:
    items, client = await _search(SEASON)
    print("\nL2 default limit: items=%d requests=%d [%s]"
          % (len(items), len(client.calls), _pages(client)))
    assert len(items) == 100
    assert len(client.calls) == 1


async def test_l3_short_month_one_request() -> None:
    items, client = await _search(JUNE)
    print("\nL3 June 2024 default limit: items=%d numberMatched=%s requests=%d [%s]"
          % (len(items), client.matched(), len(client.calls), _pages(client)))
    assert len(items) == client.matched()
    assert len(client.calls) == 1


async def test_l4_max_cloud_coverage_across_pages() -> None:
    items, client = await _search(SEASON, max_cloud_coverage=20, limit=500)
    top = max(i.properties["eo:cloud_cover"] for i in items)
    print("\nL4 max_cloud_coverage=20 limit=500: items=%d numberMatched=%s max eo:cloud_cover=%s requests=%d [%s]"
          % (len(items), client.matched(), top, len(client.calls), _pages(client)))
    assert len(items) == client.matched()
    assert top <= 20
    assert len(client.calls) >= 2


async def test_l5_sortby_cloud_cover_and_datetime() -> None:
    items, client = await _search(SEASON, sortby="eo:cloud_cover", limit=150)
    values = [i.properties["eo:cloud_cover"] for i in items]
    print("\nL5 sortby=eo:cloud_cover limit=150: items=%d requests=%d first=%s (%s) "
          "values[99]=%s values[100]=%s non-decreasing=%s"
          % (len(items), len(client.calls), items[0].id, values[0], values[99],
             values[100], values == sorted(values)))
    assert len(client.calls) == 2
    assert values == sorted(values)

    newest, client2 = await _search(SEASON, sortby="-datetime", limit=5)
    stamps = [i.datetime for i in newest]
    print("L5 sortby=-datetime limit=5: status=%s datetimes=%s"
          % (client2.calls[0]["status"], stamps))
    assert stamps == sorted(stamps, reverse=True)


@pytest.mark.parametrize("assets", [None, ["red", "nir"], ["red", "nir", "scl"]])
async def test_l6_summary_size(assets) -> None:
    items, client = await _search(JUNE, summary=True, assets=assets)
    size = len(tool_result_to_text(items))
    print("\nL6 June summary assets=%s: items=%d chars=%d" % (assets, len(items), size))
    assert size < 30_000


async def test_l7_naive_datetime_is_an_error_not_empty() -> None:
    with pytest.raises(ValidationError) as exc_info:
        await _search(("2024-04-01T00:00:00", "2024-09-30T23:59:59"))
    print("\nL7 naive datetime: [%s] %s" % (exc_info.value.category.value, exc_info.value))
    assert "RFC3339" in str(exc_info.value)


async def test_l8_multi_keeps_earth_search() -> None:
    result = await stac_search_multi(
        bbox=BBOX,
        datetime_range=SEASON,
        collections=COLLECTIONS,
        limit=300,
        endpoints={"earth-search": DEFAULT_STAC_API_URL},
    )
    (source,) = result.sources
    print("\nL8 stac_search_multi limit=300: partial=%s earth-search status=%s count=%d items=%d"
          % (result.partial, source.status, source.count, len(result.items)))
    assert result.partial is False
    assert source.status == "ok"
    assert source.count == len(result.items) > 0



async def test_live_default_limit_reports_the_match_count_and_truncation() -> None:
    """The 0.4.0 report: the season search under 20% cloud matched 160 (on
    2026-12-10) but returned 100 with nothing to say so. The tool now reports
    the catalog's count and ``truncated``; ``limit=500`` returns every match."""
    arguments = dict(
        bbox=BBOX,
        datetime_range=SEASON,
        collections=COLLECTIONS,
        max_cloud_coverage=20,
        summary=True,
    )
    server = GeoStacServer()
    try:
        default = await server.stac_search(**arguments)
        full = await server.stac_search(**arguments, limit=500)
    finally:
        await server.aclose()
    months: Dict[str, int] = {}
    for item in full.items:
        months[item.datetime[:7]] = months.get(item.datetime[:7], 0) + 1
    print(
        "\nL7 default: number_matched=%s returned=%d truncated=%s | limit=500: "
        "returned=%d truncated=%s | per month %s"
        % (default.number_matched, default.returned, default.truncated,
           full.returned, full.truncated, dict(sorted(months.items())))
    )
    assert default.number_matched is not None and default.number_matched > 100
    assert (default.returned, default.truncated) == (100, True)
    assert full.number_matched == default.number_matched
    assert (full.returned, full.truncated) == (full.number_matched, False)
    assert tool_result_to_text(default).startswith('{"number_matched": ')
