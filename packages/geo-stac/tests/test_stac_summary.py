"""Compact summary and asset-selection tests for ``stac_search`` (issue 6).

A full Earth Search Sentinel-2 item is about 21 KB, almost all of it the 35
``assets``. ``summary=True`` returns a flat :class:`StacItemSummary` per item;
``assets`` selects which hrefs it carries, or trims full items when
``summary`` is off. Full items stay the default. The 30,000-character budget
is measured with ``geo_common.runtime.tool_result_to_text``, which is what the
MCP runtime sends, on 48 features shaped like the live June 2024 Denver search
(real id, datetime, cloud-cover and 117-character href formats).
"""

from __future__ import annotations

from typing import Any, List

import httpx
import pytest

from _fake_earth_search import FakeEarthSearch
from geo_common.http import HttpClient
from geo_common.retry import RetryPolicy
from geo_common.runtime import coerce_tool_arguments, tool_result_to_text
from geo_stac.search import StacItem, StacItemSummary, stac_search
from geo_stac.server import GeoStacServer

BBOX = (-105.1, 39.6, -104.8, 39.9)
JUNE = ("2024-06-01T00:00:00Z", "2024-06-30T23:59:59Z")
COLLECTIONS = ["sentinel-2-l2a"]


def _client(handler) -> HttpClient:
    return HttpClient(RetryPolicy(max_attempts=1), transport=httpx.MockTransport(handler))


async def _search(fake, **kwargs: Any) -> List[Any]:
    client = _client(fake)
    try:
        return await stac_search(
            bbox=BBOX,
            datetime_range=JUNE,
            collections=COLLECTIONS,
            http=client,
            **kwargs,
        )
    finally:
        await client.aclose()


# --- 6.1 --------------------------------------------------------------------


@pytest.mark.parametrize("assets", [None, ["red", "nir"], ["red", "nir", "scl"]])
async def test_48_items_summary_under_30000_chars(assets) -> None:
    # Six-decimal cloud values, like the live items (e.g. 42.321509).
    fake = FakeEarthSearch(48, cloud=lambda i: 42.321509 + i / 1000)
    items = await _search(fake, summary=True, assets=assets)

    assert len(items) == 48
    assert all(len(item.hrefs) == len(assets or []) for item in items)
    text = tool_result_to_text(items)
    assert len(text) < 30_000, len(text)


# --- 6.2 --------------------------------------------------------------------


async def test_full_items_are_default() -> None:
    fake = FakeEarthSearch(3)
    items = await _search(fake)

    assert all(type(item) is StacItem for item in items)
    assert all(len(item.assets) == 35 for item in items)
    assert items[0].properties["grid:code"] == "MGRS-13SDD"


async def test_assets_trims_full_items() -> None:
    fake = FakeEarthSearch(3)
    items = await _search(fake, assets=["nir", "red", "not-an-asset"])

    for item in items:
        assert type(item) is StacItem
        assert list(item.assets) == ["nir", "red"]
        assert item.assets["red"]["href"].endswith("/B04.tif")
        # The rest of the full item is unchanged.
        assert "eo:cloud_cover" in item.properties


# --- 6.3 --------------------------------------------------------------------


async def test_summary_field_set() -> None:
    fake = FakeEarthSearch(2, cloud=lambda i: 42.321509 if i == 0 else None)
    items = await _search(fake, summary=True, assets=["scl", "red", "missing"])

    first, second = items
    assert isinstance(first, StacItemSummary)
    dumped = first.model_dump(mode="json")
    assert list(dumped) == [
        "id",
        "datetime",
        "cloud_cover",
        "bbox",
        "mgrs_tile",
        "boa_offset_applied",
        "hrefs",
    ]
    assert dumped["id"] == "S2A_13SDD_20240401_0_L2A"
    assert dumped["datetime"] == "2024-04-01T17:58:49.024000Z"
    assert dumped["cloud_cover"] == 42.321509
    assert dumped["bbox"] == [-106.1676, 38.7552, -104.8861, 39.7502]
    assert dumped["mgrs_tile"] == "13SDD"
    assert dumped["boa_offset_applied"] is True
    assert list(dumped["hrefs"]) == ["scl", "red"]
    assert dumped["hrefs"]["scl"] == (
        "https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/"
        "13/S/DD/2024/4/S2A_13SDD_20240401_0_L2A/SCL.tif"
    )
    # Missing properties become null rather than being dropped.
    assert second.cloud_cover is None
    assert second.mgrs_tile == "13SED"


async def test_summary_without_assets_has_empty_hrefs() -> None:
    fake = FakeEarthSearch(2)
    items = await _search(fake, summary=True)
    assert all(item.hrefs == {} for item in items)


async def test_summary_through_server_tool_call() -> None:
    """The MCP path: JSON arguments reach the tool and return summaries."""
    fake = FakeEarthSearch(48)
    server = GeoStacServer(http=_client(fake))
    try:
        tool = server.get_tool("stac_search")
        arguments = {
            "bbox": list(BBOX),
            "datetime_range": list(JUNE),
            "collections": COLLECTIONS,
            "summary": True,
            "assets": ["red", "nir"],
            "max_cloud_coverage": 50,
            "sortby": "eo:cloud_cover",
        }
        result = await tool.func(**coerce_tool_arguments(tool.func, arguments))
    finally:
        await server.aclose()
    items = result.items
    assert result.returned == len(items) and result.truncated is False

    assert items and all(isinstance(item, StacItemSummary) for item in items)
    assert all(item.cloud_cover <= 50 for item in items)
    assert [i.cloud_cover for i in items] == sorted(i.cloud_cover for i in items)
    assert all(set(item.hrefs) == {"red", "nir"} for item in items)
    assert fake.requests[0]["query"] == {"eo:cloud_cover": {"lte": 50.0}}
