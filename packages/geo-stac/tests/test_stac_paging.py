"""Paging tests for ``stac_search`` and ``stac_search_multi`` (issue 4, defect 5).

Earth Search answers HTTP 502 for a single Sentinel-2 page above about 267
items, so ``stac_search`` pages at most 100 items per request and follows the
catalog's ``rel="next"`` link. Earth Search returns a next link even on its
last page, so the loop also stops on a short page or once ``numberMatched`` is
reached. The searches run against :class:`FakeEarthSearch`, which mimics that
behavior, or against small hand-written handlers for the link forms Earth
Search doesn't use (``merge: true``, GET).
"""

from __future__ import annotations

import inspect
import json
from typing import Any, Dict, List

import httpx

from _fake_earth_search import SEARCH_URL, FakeEarthSearch, make_feature
from geo_common.http import HttpClient
from geo_common.retry import RetryPolicy
from geo_common.runtime import build_tool_input_schema
from geo_stac import search as search_mod
from geo_stac.search import (
    DEFAULT_LIMIT,
    DEFAULT_STAC_API_URL,
    PAGE_SIZE_MAX,
    StacItem,
    stac_search,
    stac_search_multi,
)
from geo_stac.server import GeoStacServer

#: The draft's search: Denver, April-September 2024, Sentinel-2 L2A.
BBOX = (-105.1, 39.6, -104.8, 39.9)
RANGE = ("2024-04-01T00:00:00Z", "2024-09-30T23:59:59Z")
COLLECTIONS = ["sentinel-2-l2a"]


def _client(handler) -> HttpClient:
    return HttpClient(RetryPolicy(max_attempts=1), transport=httpx.MockTransport(handler))


async def _search(fake: FakeEarthSearch, **kwargs: Any) -> List[Any]:
    client = _client(fake)
    try:
        return await stac_search(
            bbox=BBOX,
            datetime_range=RANGE,
            collections=COLLECTIONS,
            http=client,
            **kwargs,
        )
    finally:
        await client.aclose()


# --- 4.1 --------------------------------------------------------------------


async def test_limit_500_returns_all_matched_items() -> None:
    """291 matches with limit 500: all 291 come back in pages of 100, no 502."""
    fake = FakeEarthSearch(291, max_page=267)
    items = await _search(fake, limit=500)

    assert len(items) == 291
    assert len({item.id for item in items}) == 291
    assert [body["limit"] for body in fake.requests] == [100, 100, 100]


async def test_default_limit_returns_one_page_of_100() -> None:
    fake = FakeEarthSearch(291, max_page=267)
    items = await _search(fake)

    assert len(items) == 100
    assert len(fake.requests) == 1
    assert fake.requests[0]["limit"] == 100


# --- 4.2 --------------------------------------------------------------------


async def test_short_page_with_next_link_makes_one_request() -> None:
    """48 matches: one request, although the page carries a next link."""
    for limit in (DEFAULT_LIMIT, 1000):
        fake = FakeEarthSearch(48)
        items = await _search(fake, limit=limit)
        assert len(items) == 48
        assert len(fake.requests) == 1


# --- 4.3 --------------------------------------------------------------------


def _feature_page(start: int, count: int) -> List[Dict[str, Any]]:
    return [make_feature(i, cloud=1.0) for i in range(start, start + count)]


async def test_post_next_body_sent_unchanged() -> None:
    """A ``POST, merge: false`` next link is followed with its body as given."""
    next_body = {"token": "page-2", "limit": 2, "collections": COLLECTIONS, "extra": [1, 2]}
    seen: List[Dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append({"method": request.method, "url": str(request.url), "body": body})
        if len(seen) == 1:
            return httpx.Response(
                200,
                json={
                    "features": _feature_page(0, 2),
                    "links": [
                        {
                            "rel": "next",
                            "method": "POST",
                            "merge": False,
                            "href": SEARCH_URL + "?p=2",
                            "body": next_body,
                        }
                    ],
                },
            )
        return httpx.Response(200, json={"features": _feature_page(2, 2)})

    client = _client(handler)
    try:
        items = await stac_search(
            bbox=BBOX, datetime_range=RANGE, limit=4, page_size=2, http=client
        )
    finally:
        await client.aclose()

    assert len(items) == 4
    assert len(seen) == 2
    assert seen[1]["method"] == "POST"
    assert seen[1]["url"] == SEARCH_URL + "?p=2"
    assert seen[1]["body"] == next_body


async def test_merge_true_merges_into_current_body() -> None:
    seen: List[Dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        if len(seen) == 1:
            return httpx.Response(
                200,
                json={
                    "features": _feature_page(0, 2),
                    "links": [
                        {
                            "rel": "next",
                            "method": "POST",
                            "merge": True,
                            "href": SEARCH_URL,
                            "body": {"token": "page-2"},
                        }
                    ],
                },
            )
        return httpx.Response(200, json={"features": _feature_page(2, 1)})

    client = _client(handler)
    try:
        items = await stac_search(
            bbox=BBOX,
            datetime_range=RANGE,
            collections=COLLECTIONS,
            limit=10,
            page_size=2,
            max_cloud_coverage=30,
            http=client,
        )
    finally:
        await client.aclose()

    assert len(items) == 3
    assert seen[1] == {**seen[0], "token": "page-2"}
    assert seen[1]["query"] == {"eo:cloud_cover": {"lte": 30.0}}


async def test_get_next_href_followed() -> None:
    """A next link without a method (the STAC default) is followed with GET."""
    seen: List[httpx.Request] = []
    next_href = SEARCH_URL + "?token=page-2&limit=2"

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if len(seen) == 1:
            return httpx.Response(
                200,
                json={
                    "features": _feature_page(0, 2),
                    "links": [{"rel": "next", "href": next_href}],
                },
            )
        return httpx.Response(200, json={"features": _feature_page(2, 1)})

    client = _client(handler)
    try:
        items = await stac_search(
            bbox=BBOX, datetime_range=RANGE, limit=10, page_size=2, http=client
        )
    finally:
        await client.aclose()

    assert len(items) == 3
    assert [r.method for r in seen] == ["POST", "GET"]
    assert str(seen[1].url) == next_href


# --- 4.4 --------------------------------------------------------------------


async def test_stops_at_number_matched() -> None:
    """200 matches in two full pages: no third request despite the next link."""
    fake = FakeEarthSearch(200)
    items = await _search(fake, limit=500)

    assert len(items) == 200
    assert len(fake.requests) == 2


async def test_stops_without_next_link() -> None:
    calls: List[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(200, json={"features": _feature_page(0, 2)})

    client = _client(handler)
    try:
        items = await stac_search(
            bbox=BBOX, datetime_range=RANGE, limit=10, page_size=2, http=client
        )
    finally:
        await client.aclose()

    assert len(items) == 2
    assert len(calls) == 1


async def test_stops_when_next_link_repeats_the_request() -> None:
    """A next link that repeats the request just sent is not followed (loop guard)."""
    calls: List[Dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body)
        return httpx.Response(
            200,
            json={
                "features": _feature_page(len(calls) * 2, 2),
                "links": [
                    {"rel": "next", "method": "POST", "href": str(request.url), "body": body}
                ],
            },
        )

    client = _client(handler)
    try:
        items = await stac_search(
            bbox=BBOX, datetime_range=RANGE, limit=10, page_size=2, http=client
        )
    finally:
        await client.aclose()

    assert len(items) == 2
    assert len(calls) == 1


async def test_page_limit_never_exceeds_100() -> None:
    fake = FakeEarthSearch(2013)
    items = await _search(fake, limit=1000)

    assert len(items) == 1000
    assert len(fake.requests) == 10
    assert all(body["limit"] <= PAGE_SIZE_MAX for body in fake.requests)


async def test_limit_below_page_size_requests_only_limit() -> None:
    fake = FakeEarthSearch(291)
    items = await _search(fake, limit=10)

    assert len(items) == 10
    assert [body["limit"] for body in fake.requests] == [10]


# --- 4.5 (report defect 5) ----------------------------------------------------


async def test_multi_keeps_earth_search_for_large_search() -> None:
    """stac_search_multi no longer drops Earth Search for a 291-match search."""
    fake = FakeEarthSearch(291, max_page=267)
    client = _client(fake)
    try:
        result = await stac_search_multi(
            bbox=BBOX,
            datetime_range=RANGE,
            collections=COLLECTIONS,
            limit=300,
            http=client,
            endpoints={"earth-search": DEFAULT_STAC_API_URL},
        )
    finally:
        await client.aclose()

    assert result.partial is False
    (source,) = result.sources
    assert source.status == "ok"
    assert source.count == 291
    assert len(result.items) == 291
    assert all(body["limit"] <= PAGE_SIZE_MAX for body in fake.requests)


# --- 4.6 --------------------------------------------------------------------


def test_default_limits_are_100() -> None:
    assert DEFAULT_LIMIT == 100
    server = GeoStacServer()
    for func in (stac_search, stac_search_multi, server.stac_search, server.stac_search_multi):
        assert inspect.signature(func).parameters["limit"].default == 100


async def test_server_default_limit_sends_page_of_100() -> None:
    fake = FakeEarthSearch(291, max_page=267)
    server = GeoStacServer(http=_client(fake))
    try:
        result = await server.stac_search(bbox=BBOX, datetime_range=RANGE)
    finally:
        await server.aclose()

    assert (result.number_matched, result.returned, result.truncated) == (291, 100, True)
    assert len(result.items) == 100
    assert [body["limit"] for body in fake.requests] == [100]
    assert all(isinstance(item, StacItem) for item in result.items)


def test_server_tool_schema_exposes_new_params() -> None:
    server = GeoStacServer()
    schema = build_tool_input_schema(server.get_tool("stac_search").func)
    props = schema["properties"]

    assert props["max_cloud_coverage"] == {"type": "number"}
    assert props["sortby"] == {"type": "string"}
    assert props["summary"] == {"type": "boolean"}
    assert props["assets"] == {"type": "array"}
    assert props["limit"] == {"type": "integer"}
    # page_size is internal to the module function, not on the MCP tool.
    assert "page_size" not in props
    assert schema["required"] == ["bbox", "datetime_range"]
    assert "page_size" in inspect.signature(search_mod.stac_search).parameters
