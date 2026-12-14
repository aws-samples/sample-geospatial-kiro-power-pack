"""``stac_search`` reports how many items matched and whether ``limit`` cut them.

Before 0.5.0 the tool returned a bare list. With the default ``limit`` of 100,
a search matching 160 items returned the newest 100 with nothing to say more
existed, so an agent counting scenes per month saw the oldest months as empty.
The tool now returns ``{number_matched, returned, truncated, items}``, and the
federated search reports ``returned``/``truncated`` plus each catalog's count.

Catalogs differ in what they report (checked live 2026-12-10): Earth Search and
USGS send ``numberMatched``, CMR-STAC only ``context.matched``, and Planetary
Computer and Copernicus neither. Without a count, ``truncated`` comes from
paging: true when the search stopped at ``limit`` and the catalog still offered
a next page.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlsplit

import httpx

from _fake_earth_search import FakeEarthSearch, make_feature
from geo_common.http import HttpClient
from geo_common.retry import RetryPolicy
from geo_common.runtime import coerce_tool_arguments, tool_result_to_text
from geo_stac.search import (
    StacItemSearchResult,
    stac_search,
    stac_search_multi,
    stac_search_result,
)
from geo_stac.server import GeoStacServer

BBOX = (-105.1, 39.6, -104.8, 39.9)
RANGE = ("2024-04-01T00:00:00Z", "2024-09-30T23:59:59Z")
COLLECTIONS = ["sentinel-2-l2a"]


def _client(handler) -> HttpClient:
    return HttpClient(RetryPolicy(max_attempts=1), transport=httpx.MockTransport(handler))


class FakeCountlessCatalog:
    """A catalog that reports no match count (like Planetary Computer).

    Answers the first POST with up to ``limit`` features and pages with GET
    ``?token=<offset>`` next links. ``next_on_last_page`` keeps offering a next
    link on a full last page; ``ignore_limit`` returns ``page`` features
    whatever ``limit`` asked for.
    """

    def __init__(
        self,
        n_items: int,
        *,
        root: str = "https://catalog.example/api/stac/v1",
        prefix: str = "",
        next_on_last_page: bool = True,
        ignore_limit: Optional[int] = None,
        count_key: Optional[str] = None,
    ) -> None:
        self.root = root
        self.features = []
        for i in range(n_items):
            feature = make_feature(i, cloud=1.0)
            feature["id"] = prefix + feature["id"]
            self.features.append(feature)
        self.next_on_last_page = next_on_last_page
        self.ignore_limit = ignore_limit
        self.count_key = count_key
        self.requests: List[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append("%s %s" % (request.method, request.url))
        if request.method == "POST":
            body = json.loads(request.content)
            offset, limit = 0, int(body["limit"])
        else:
            query = parse_qs(urlsplit(str(request.url)).query)
            offset, limit = int(query["token"][0]), int(query["limit"][0])
        size = self.ignore_limit or limit
        page = self.features[offset : offset + size]
        more = offset + len(page) < len(self.features)
        links: List[Dict[str, Any]] = []
        if more or (self.next_on_last_page and len(page) == limit):
            links.append(
                {
                    "rel": "next",
                    "href": "%s/search?token=%d&limit=%d" % (self.root, offset + size, limit),
                    "method": "GET",
                }
            )
        payload: Dict[str, Any] = {"type": "FeatureCollection", "features": page, "links": links}
        if self.count_key == "context":
            payload["context"] = {"matched": len(self.features), "returned": len(page)}
        return httpx.Response(200, json=payload)


async def _search(handler, **kwargs) -> StacItemSearchResult:
    client = _client(handler)
    try:
        return await stac_search_result(
            bbox=BBOX, datetime_range=RANGE, collections=COLLECTIONS, http=client, **kwargs
        )
    finally:
        await client.aclose()


# ---------------------------------------------------------------------------
# A catalog that reports numberMatched (Earth Search)
# ---------------------------------------------------------------------------


async def test_issue_search_reports_160_matched_100_returned_truncated() -> None:
    """The reported case: 160 matches, default limit 100."""
    fake = FakeEarthSearch(160)
    result = await _search(fake, summary=True)
    assert (result.number_matched, result.returned, result.truncated) == (160, 100, True)
    assert len(result.items) == 100
    assert [body["limit"] for body in fake.requests] == [100]


async def test_raising_the_limit_returns_every_match_untruncated() -> None:
    fake = FakeEarthSearch(160)
    result = await _search(fake, summary=True, limit=500)
    assert (result.number_matched, result.returned, result.truncated) == (160, 160, False)
    assert len(fake.requests) == 2


async def test_exactly_limit_matches_with_a_count_is_not_truncated() -> None:
    """Earth Search offers a next link even on its last page; the count wins."""
    fake = FakeEarthSearch(100)
    result = await _search(fake)
    assert (result.number_matched, result.returned, result.truncated) == (100, 100, False)
    assert len(fake.requests) == 1


async def test_cloud_filter_count_is_the_filtered_count() -> None:
    fake = FakeEarthSearch(300, cloud=lambda i: float(i % 100))
    result = await _search(fake, max_cloud_coverage=19, summary=True)
    assert result.number_matched == 60 and result.returned == 60
    assert result.truncated is False


# ---------------------------------------------------------------------------
# Catalogs that report no count, or only context.matched
# ---------------------------------------------------------------------------


async def test_no_count_and_another_page_offered_is_truncated() -> None:
    fake = FakeCountlessCatalog(150, next_on_last_page=False)
    result = await _search(fake, api_url=fake.root)
    assert (result.number_matched, result.returned, result.truncated) == (None, 100, True)
    assert len(fake.requests) == 1


async def test_no_count_and_a_short_page_is_not_truncated() -> None:
    fake = FakeCountlessCatalog(60)
    result = await _search(fake, api_url=fake.root)
    assert (result.number_matched, result.returned, result.truncated) == (None, 60, False)


async def test_no_count_exactly_limit_without_next_link_is_not_truncated() -> None:
    fake = FakeCountlessCatalog(100, next_on_last_page=False)
    result = await _search(fake, api_url=fake.root)
    assert (result.returned, result.truncated) == (100, False)


async def test_no_count_exactly_limit_with_next_link_is_reported_truncated() -> None:
    """The documented imprecision: with no count, a full last page that still
    offers a next link cannot be told apart from more matches."""
    fake = FakeCountlessCatalog(100, next_on_last_page=True)
    result = await _search(fake, api_url=fake.root)
    assert (result.returned, result.truncated) == (100, True)


async def test_paging_without_count_collects_to_the_limit() -> None:
    fake = FakeCountlessCatalog(250, next_on_last_page=False)
    result = await _search(fake, api_url=fake.root, limit=500)
    assert (result.number_matched, result.returned, result.truncated) == (None, 250, False)
    assert len(fake.requests) == 3


async def test_context_matched_is_used_as_the_count() -> None:
    """CMR-STAC reports only context.matched."""
    fake = FakeCountlessCatalog(150, count_key="context")
    result = await _search(fake, api_url=fake.root)
    assert (result.number_matched, result.returned, result.truncated) == (150, 100, True)


async def test_a_page_larger_than_requested_proves_truncation() -> None:
    """A catalog that ignores ``limit`` returns more than was taken."""
    fake = FakeCountlessCatalog(200, ignore_limit=80, next_on_last_page=False)
    result = await _search(fake, api_url=fake.root, limit=50)
    assert (result.returned, result.truncated) == (50, True)


# ---------------------------------------------------------------------------
# The library list function and the MCP tool
# ---------------------------------------------------------------------------


async def test_library_stac_search_still_returns_the_item_list() -> None:
    fake = FakeEarthSearch(160)
    client = _client(fake)
    try:
        items = await stac_search(bbox=BBOX, datetime_range=RANGE, http=client)
    finally:
        await client.aclose()
    assert isinstance(items, list) and len(items) == 100


async def test_tool_result_json_puts_the_counts_first() -> None:
    """A preview of a large result still shows the counts."""
    fake = FakeEarthSearch(160, cloud=lambda i: 5.0)  # all under the 20% filter
    server = GeoStacServer(http=_client(fake))
    try:
        tool = server.get_tool("stac_search")
        arguments = {
            "bbox": list(BBOX),
            "datetime_range": list(RANGE),
            "collections": COLLECTIONS,
            "max_cloud_coverage": 20,
            "summary": True,
        }
        result = await tool.func(**coerce_tool_arguments(tool.func, arguments))
    finally:
        await server.aclose()
    text = tool_result_to_text(result)
    assert text.startswith('{"number_matched": 160, "returned": 100, "truncated": true, "items": [')
    payload = json.loads(text)
    assert len(payload["items"]) == 100 and set(payload["items"][0]) >= {"id", "datetime"}


def test_tool_description_tells_agents_about_truncation() -> None:
    description = GeoStacServer().get_tool("stac_search").description
    assert "truncated" in description and "number_matched" in description
    assert "newest items first" in description


# ---------------------------------------------------------------------------
# Federated search
# ---------------------------------------------------------------------------


def _router(catalogs: Dict[str, FakeCountlessCatalog]):
    def handler(request: httpx.Request) -> httpx.Response:
        return catalogs[request.url.host](request)

    return handler


async def _multi(catalogs: Dict[str, FakeCountlessCatalog], **kwargs):
    client = _client(_router({urlsplit(c.root).hostname: c for c in catalogs.values()}))
    try:
        return await stac_search_multi(
            bbox=BBOX,
            datetime_range=RANGE,
            collections=COLLECTIONS,
            http=client,
            endpoints={name: c.root for name, c in catalogs.items()},
            dedupe="id",
            **kwargs,
        )
    finally:
        await client.aclose()


async def test_multi_reports_per_source_counts_and_truncation() -> None:
    catalogs = {
        "a": FakeCountlessCatalog(150, root="https://a.example/v1", prefix="a-", count_key="context"),
        "b": FakeCountlessCatalog(150, root="https://b.example/v1", prefix="b-", next_on_last_page=False),
    }
    result = await _multi(catalogs)
    assert (result.returned, result.truncated, result.partial) == (100, True, False)
    by_name = {s.name: s for s in result.sources}
    assert (by_name["a"].number_matched, by_name["a"].truncated, by_name["a"].count) == (150, True, 50)
    assert (by_name["b"].number_matched, by_name["b"].truncated, by_name["b"].count) == (None, True, 50)


async def test_multi_merge_cut_alone_is_truncated() -> None:
    """Neither catalog was cut, but the merged 120 exceed the limit of 100."""
    catalogs = {
        "a": FakeCountlessCatalog(60, root="https://a.example/v1", prefix="a-"),
        "b": FakeCountlessCatalog(60, root="https://b.example/v1", prefix="b-"),
    }
    result = await _multi(catalogs)
    assert (result.returned, result.truncated) == (100, True)
    assert all(s.truncated is False for s in result.sources)


async def test_multi_left_over_duplicates_are_not_truncation() -> None:
    catalogs = {
        "a": FakeCountlessCatalog(60, root="https://a.example/v1"),
        "b": FakeCountlessCatalog(60, root="https://b.example/v1"),
    }
    result = await _multi(catalogs)
    assert (result.returned, result.truncated) == (60, False)


async def test_multi_everything_fits_is_not_truncated() -> None:
    catalogs = {
        "a": FakeCountlessCatalog(10, root="https://a.example/v1", prefix="a-"),
        "b": FakeCountlessCatalog(10, root="https://b.example/v1", prefix="b-"),
    }
    result = await _multi(catalogs)
    assert (result.returned, result.truncated) == (20, False)
    assert tool_result_to_text(result).startswith('{"returned": 20, "truncated": false, "partial": false')
