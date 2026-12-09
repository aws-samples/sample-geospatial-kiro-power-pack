"""Gated live checks against a real Sentinel-2 L2A scene on Earth Search.

Skipped unless ``RUN_LIVE_RASTER=1``. Reads anonymously over HTTPS from the
public ``sentinel-cogs`` bucket (no AWS credentials), scene
``S2B_13TEE_20240606_0_L2A`` (Denver, EPSG:32613):

    RUN_LIVE_RASTER=1 pytest packages/geo-raster/tests/test_geo_raster_live.py

Covers the value budget, window ``crs``, ``band_math`` with ``assets``, the
grid-mismatch error, and the zone ``crs``/``hint`` on real files.
"""

from __future__ import annotations

import math
import os
import time

import pytest

from geo_common.errors import ValidationError
from geo_raster import (
    FeatureCollection,
    GeoRasterServer,
    band_math,
    read_window,
    zonal_band_math,
    zonal_statistics,
)
from geo_raster._netguard import GuardedAsyncTransport

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        os.environ.get("RUN_LIVE_RASTER") != "1",
        reason="set RUN_LIVE_RASTER=1 to run the live Sentinel-2 raster checks",
    ),
]

BASE = (
    "https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/"
    "13/T/EE/2024/6/S2B_13TEE_20240606_0_L2A/"
)
DENVER_UTM = [499980, 4390200, 517100, 4416670]
LONLAT_BOX = [-104.95, 39.7, -104.949, 39.701]
SQUARE_UTM = [500000, 4395000, 500500, 4395500]
NDVI = "(B08 - B04) / (B08 + B04)"


def _polygon(min_x, min_y, max_x, max_y) -> FeatureCollection:
    ring = [[min_x, min_y], [max_x, min_y], [max_x, max_y], [min_x, max_y], [min_x, min_y]]
    return FeatureCollection(
        features=[
            {
                "type": "Feature",
                "properties": {"zone_id": "box"},
                "geometry": {"type": "Polygon", "coordinates": [ring]},
            }
        ]
    )


@pytest.fixture
async def http():
    # The default server's client, so every live read also passes through the
    # private-address guard (public HTTPS hosts must keep working).
    server = GeoRasterServer()
    assert isinstance(server.http._client._transport, GuardedAsyncTransport)
    try:
        yield server.http
    finally:
        await server.aclose()


async def test_live_l1_city_window_rejected_by_budget(http) -> None:
    started = time.monotonic()
    with pytest.raises(ValidationError) as exc:
        await read_window(asset_href=BASE + "B04.tif", window={"bbox": DENVER_UTM}, http=http)
    elapsed = time.monotonic() - started
    message = str(exc.value)
    print(f"L1 ({elapsed:.2f} s): {message}")
    assert "1712 x 2647 pixels x 1 band = 4,531,664 values" in message
    assert "262,144" in message
    assert elapsed < 10


async def test_live_l2_lonlat_box_with_crs(http) -> None:
    result = await read_window(
        asset_href=BASE + "B04.tif",
        window={"bbox": LONLAT_BOX, "crs": "EPSG:4326"},
        http=http,
    )
    print(f"L2: width={result.width} height={result.height} dtype={result.dtype}")
    assert (result.width, result.height, result.dtype) == (10, 12, "uint16")


async def test_live_l3_lonlat_box_without_crs(http) -> None:
    with pytest.raises(ValidationError) as exc:
        await read_window(asset_href=BASE + "B04.tif", window={"bbox": LONLAT_BOX}, http=http)
    message = str(exc.value)
    print(f"L3: {message}")
    assert "EPSG:32613" in message and '"crs"' in message and "transform_crs" in message


async def test_live_l4_ndvi_from_two_files_matches_zonal_band_math(http) -> None:
    assets = {"B08": BASE + "B08.tif", "B04": BASE + "B04.tif"}
    result = await band_math(
        assets=assets, expression=NDVI, window={"bbox": SQUARE_UTM}, http=http
    )
    finite = [v for v in result.band(0) if not math.isnan(v)]
    mean = sum(finite) / len(finite)
    zonal = await zonal_band_math(
        assets=assets, expression=NDVI, zones=_polygon(*SQUARE_UTM), http=http
    )
    stats = zonal[0].statistics
    print(
        f"L4: band_math {result.width}x{result.height}, finite={len(finite)}, "
        f"mean={mean:.6f}; zonal_band_math count={stats['count']}, mean={stats['mean']:.6f}"
    )
    assert (result.width, result.height) == (50, 50)
    assert stats["count"] == len(finite) == 2500
    assert mean == pytest.approx(stats["mean"], abs=1e-9)
    assert mean == pytest.approx(0.168, abs=0.001)


async def test_live_l5_mixed_resolution_rejected_and_20m_pair_works(http) -> None:
    with pytest.raises(ValidationError) as exc:
        await band_math(
            assets={"B11": BASE + "B11.tif", "B08": BASE + "B08.tif"},
            expression="(B11 - B08) / (B11 + B08)",
            window={"bbox": SQUARE_UTM},
            http=http,
        )
    message = str(exc.value)
    print(f"L5: {message}")
    for text in ("B8A", "B11", "B12", "B08"):
        assert text in message

    ndbi = await band_math(
        assets={"B11": BASE + "B11.tif", "B8A": BASE + "B8A.tif"},
        expression="(B11 - B8A) / (B11 + B8A)",
        window={"bbox": SQUARE_UTM},
        http=http,
    )
    finite = [v for v in ndbi.band(0) if not math.isnan(v)]
    print(
        f"L5b: NDBI {ndbi.width}x{ndbi.height}, finite={len(finite)}, "
        f"mean={sum(finite) / len(finite):.6f}"
    )
    assert (ndbi.width, ndbi.height) == (25, 25)


async def test_live_l6_lonlat_zone_hint_and_crs(http) -> None:
    zones = _polygon(*LONLAT_BOX)
    bare = await zonal_statistics(raster_href=BASE + "B04.tif", zones=zones, http=http)
    print(f"L6 without crs: no_data={bare[0].no_data} hint={bare[0].hint!r}")
    assert bare[0].no_data is True
    assert bare[0].hint is not None and "EPSG:32613" in bare[0].hint

    transformed = await zonal_statistics(
        raster_href=BASE + "B04.tif", zones=zones, crs="EPSG:4326", http=http
    )
    stats = transformed[0].statistics
    print(f"L6 with crs: no_data={transformed[0].no_data} statistics={stats}")
    assert transformed[0].no_data is False
    assert 80 <= stats["count"] <= 120
