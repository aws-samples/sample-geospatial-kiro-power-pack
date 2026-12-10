"""Cloud-cover filter, ``sortby`` and 4xx tests for geo-stac (issue 5, defect 4).

* ``max_cloud_coverage`` maps to the STAC Query extension
  ``{"eo:cloud_cover": {"lte": v}}`` on every page.
* ``sortby`` maps the agent-facing string (``"eo:cloud_cover"``,
  ``"-datetime"``) to the STAC POST form with the ``properties.`` prefix
  Earth Search needs.
* Bad local values raise a ``ValidationError`` before any request.
* An upstream HTTP 4xx is an error, not an empty list: 400/422 ->
  ``ValidationError``, 404 -> ``NotFoundError``, other 4xx ->
  ``UpstreamError``, for ``stac_search`` (every page), ``list_collections``
  and each ``stac_search_multi`` source.
"""

from __future__ import annotations

import random
from typing import Any, Dict, List

import httpx
import pytest

from _fake_earth_search import FakeEarthSearch
from geo_common.errors import (
    ErrorCategory,
    NotFoundError,
    UpstreamError,
    ValidationError,
)
from geo_common.http import HttpClient
from geo_common.retry import RetryPolicy
from geo_stac.search import (
    _parse_sortby,
    list_collections,
    stac_search,
    stac_search_multi,
)
from geo_stac.server import GeoStacServer

BBOX = (-105.1, 39.6, -104.8, 39.9)
RANGE = ("2024-04-01T00:00:00Z", "2024-09-30T23:59:59Z")
COLLECTIONS = ["sentinel-2-l2a"]
RFC3339_400 = (
    "2024-04-01T00:00:00/2024-09-30T23:59:59 does not match RFC3339 format"
)


def _client(handler) -> HttpClient:
    return HttpClient(RetryPolicy(max_attempts=1), transport=httpx.MockTransport(handler))


def _denver_clouds() -> List[float]:
    """291 cloud values, 160 of them <= 20 (one exactly 20), shuffled."""
    low = [round(20.0 * i / 159, 6) for i in range(160)]
    high = [round(20.5 + 0.5 * i, 6) for i in range(131)]
    clouds = low + high
    random.Random(7).shuffle(clouds)
    return clouds


async def _search(fake, **kwargs: Any) -> List[Any]:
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


# --- 5.1 --------------------------------------------------------------------


async def test_max_cloud_coverage_maps_to_query_lte_on_every_page() -> None:
    clouds = _denver_clouds()
    fake = FakeEarthSearch(291, cloud=lambda i: clouds[i])
    items = await _search(fake, max_cloud_coverage=20, limit=500)

    assert len(items) == 160
    assert max(item.properties["eo:cloud_cover"] for item in items) == 20.0
    assert len(fake.requests) == 2
    for body in fake.requests:
        assert body["query"] == {"eo:cloud_cover": {"lte": 20.0}}


# --- 5.2 --------------------------------------------------------------------


@pytest.mark.parametrize(
    "value,expected",
    [
        ("eo:cloud_cover", [{"field": "properties.eo:cloud_cover", "direction": "asc"}]),
        ("-datetime", [{"field": "properties.datetime", "direction": "desc"}]),
        ("+id", [{"field": "id", "direction": "asc"}]),
        ("-collection", [{"field": "collection", "direction": "desc"}]),
        (
            "properties.eo:cloud_cover",
            [{"field": "properties.eo:cloud_cover", "direction": "asc"}],
        ),
        (
            "eo:cloud_cover, -datetime",
            [
                {"field": "properties.eo:cloud_cover", "direction": "asc"},
                {"field": "properties.datetime", "direction": "desc"},
            ],
        ),
        (None, None),
    ],
)
def test_sortby_mapping(value, expected) -> None:
    assert _parse_sortby(value) == expected


async def test_sortby_mapping_and_order() -> None:
    """Least cloudy first, non-decreasing across the page boundary."""
    clouds = _denver_clouds()
    fake = FakeEarthSearch(291, cloud=lambda i: clouds[i])
    items = await _search(fake, sortby="eo:cloud_cover", limit=150)

    values = [item.properties["eo:cloud_cover"] for item in items]
    assert len(items) == 150
    assert values[0] == min(clouds)
    assert values == sorted(values)
    assert len(fake.requests) == 2
    for body in fake.requests:
        assert body["sortby"] == [
            {"field": "properties.eo:cloud_cover", "direction": "asc"}
        ]


async def test_sortby_descending_datetime() -> None:
    fake = FakeEarthSearch(48)
    items = await _search(fake, sortby="-datetime")
    stamps = [item.datetime for item in items]
    assert stamps == sorted(stamps, reverse=True)


# --- 5.3 (report defect 4) ----------------------------------------------------


@pytest.mark.parametrize(
    "kwargs,parameter",
    [
        ({"max_cloud_coverage": True}, "max_cloud_coverage"),
        ({"max_cloud_coverage": "20"}, "max_cloud_coverage"),
        ({"max_cloud_coverage": -1}, "max_cloud_coverage"),
        ({"max_cloud_coverage": 100.5}, "max_cloud_coverage"),
        ({"max_cloud_coverage": float("nan")}, "max_cloud_coverage"),
        ({"max_cloud_coverage": float("inf")}, "max_cloud_coverage"),
        ({"sortby": ""}, "sortby"),
        ({"sortby": "   "}, "sortby"),
        ({"sortby": "eo:cloud cover"}, "sortby"),
        ({"sortby": ","}, "sortby"),
        ({"sortby": "-"}, "sortby"),
        ({"sortby": "eo:cloud_cover;drop"}, "sortby"),
        ({"sortby": ["eo:cloud_cover"]}, "sortby"),
        ({"summary": "yes"}, "summary"),
        ({"summary": 1}, "summary"),
        ({"assets": "red"}, "assets"),
        ({"assets": ["red", ""]}, "assets"),
        ({"assets": ["red", 4]}, "assets"),
        ({"page_size": 101}, "page_size"),
        ({"page_size": 0}, "page_size"),
    ],
)
async def test_invalid_local_values_rejected_before_request(kwargs, parameter) -> None:
    fake = FakeEarthSearch(10)
    with pytest.raises(ValidationError) as exc_info:
        await _search(fake, **kwargs)
    assert exc_info.value.detail["parameter"] == parameter
    assert fake.requests == []


def test_max_cloud_coverage_boundaries_accepted() -> None:
    from geo_stac.search import _validate_max_cloud_coverage

    assert _validate_max_cloud_coverage(0) == 0.0
    assert _validate_max_cloud_coverage(100) == 100.0
    assert _validate_max_cloud_coverage(None) is None


def _rejecting(status: int, payload: Any = None, text: str = None):
    def handler(request: httpx.Request) -> httpx.Response:
        if text is not None:
            return httpx.Response(status, text=text)
        return httpx.Response(status, json=payload)

    return handler


async def test_upstream_400_is_validation_error_not_empty() -> None:
    """Earth Search's RFC3339 rejection is a validation error, not ``[]``."""
    handler = _rejecting(400, {"code": "BadRequest", "description": RFC3339_400})
    with pytest.raises(ValidationError) as exc_info:
        await _search(handler)
    err = exc_info.value
    assert err.category is ErrorCategory.VALIDATION
    assert "HTTP 400" in str(err)
    assert "does not match RFC3339 format" in str(err)
    assert err.detail["status_code"] == 400
    assert err.source == "earth-search.aws.element84.com"

    # The same through the server (the MCP path) stays a validation error.
    server = GeoStacServer(http=_client(handler))
    try:
        with pytest.raises(ValidationError, match="RFC3339"):
            await server.stac_search(bbox=BBOX, datetime_range=RANGE)
    finally:
        await server.aclose()


async def test_upstream_422_is_validation_error() -> None:
    handler = _rejecting(
        422, {"detail": [{"loc": ["body", "limit"], "msg": "bad limit"}]}
    )
    with pytest.raises(ValidationError, match="HTTP 422.*bad limit"):
        await _search(handler)


async def test_upstream_400_on_a_later_page_is_an_error() -> None:
    """A rejection on page 2 raises; the first page is not returned as partial."""
    fake = FakeEarthSearch(291)

    def handler(request: httpx.Request) -> httpx.Response:
        if fake.requests:
            fake.requests.append({})
            return httpx.Response(400, json={"description": "bad next token"})
        return fake(request)

    with pytest.raises(ValidationError, match="bad next token"):
        await _search(handler, limit=300)


async def test_sort_field_rejected_upstream_is_an_error() -> None:
    """A sort field the catalog rejects (HTTP 400) is an error, not ``[]``."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={
                "code": "BadRequest",
                "description": "No mapping found for [properties.not_indexed] in order to sort on",
            },
        )

    with pytest.raises(ValidationError, match=r"No mapping found for \[properties.not_indexed\]"):
        await _search(handler, sortby="not_indexed")


@pytest.mark.parametrize(
    "status,exc_type,category",
    [
        (404, NotFoundError, ErrorCategory.NOT_FOUND),
        (405, UpstreamError, ErrorCategory.UPSTREAM),
        (409, UpstreamError, ErrorCategory.UPSTREAM),
        (410, UpstreamError, ErrorCategory.UPSTREAM),
    ],
)
async def test_upstream_404_and_other_4xx(status, exc_type, category) -> None:
    with pytest.raises(exc_type) as exc_info:
        await _search(_rejecting(status, {"message": "nope %d" % status}))
    assert exc_info.value.category is category
    assert "HTTP %d: nope %d" % (status, status) in str(exc_info.value)


async def test_non_json_4xx_body_is_quoted_and_truncated() -> None:
    with pytest.raises(NotFoundError) as exc_info:
        await _search(_rejecting(404, text="<html>" + "x" * 1000 + "</html>"))
    message = str(exc_info.value)
    assert message.startswith("earth-search.aws.element84.com rejected the request with HTTP 404: <html>")
    assert len(exc_info.value.original) == 300


async def test_list_collections_4xx_is_error() -> None:
    for status, exc_type in ((404, NotFoundError), (400, ValidationError), (418, UpstreamError)):
        client = _client(_rejecting(status, {"description": "no collections here"}))
        try:
            with pytest.raises(exc_type, match="no collections here"):
                await list_collections(catalog="earth-search", http=client)
        finally:
            await client.aclose()


async def test_multi_records_4xx_source_as_error() -> None:
    good = FakeEarthSearch(5)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "bad.example.test":
            return httpx.Response(400, json={"description": "unsupported parameter"})
        return good(request)

    client = _client(handler)
    try:
        result = await stac_search_multi(
            bbox=BBOX,
            datetime_range=RANGE,
            http=client,
            endpoints={
                "earth-search": "https://earth-search.aws.element84.com/v1",
                "bad": "https://bad.example.test/v1",
            },
        )
    finally:
        await client.aclose()

    assert result.partial is True
    by_name: Dict[str, Any] = {s.name: s for s in result.sources}
    assert by_name["earth-search"].status == "ok"
    assert by_name["earth-search"].count == 5
    assert by_name["bad"].status == "error"
    assert by_name["bad"].category == "validation"
    assert "unsupported parameter" in by_name["bad"].error
