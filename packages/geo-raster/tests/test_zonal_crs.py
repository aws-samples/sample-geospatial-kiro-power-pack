"""Zone CRS tests for ``zonal_statistics`` and ``zonal_band_math`` (issue 3, defect 2).

A lon/lat zone on a UTM raster used to return a bare ``no_data: true``. Now
``crs`` transforms the zones to the raster's CRS, and without ``crs`` a result
where every zone is no_data because of lon/lat zones carries a ``hint``.
"""

from __future__ import annotations

from typing import List

import pytest
from pyproj import Transformer

from _cogbuild import RecordingByteRangeReader, build_cog
from geo_common.errors import ValidationError
from geo_common.runtime import tool_result_to_text
from geo_raster import FeatureCollection, zonal_band_math, zonal_statistics

_GT_UTM = (504000.0, 10.0, 0.0, 4395000.0, 0.0, -10.0)
_SIZE = 64
_RING_LONLAT = [
    [-104.95, 39.7],
    [-104.949, 39.7],
    [-104.949, 39.701],
    [-104.95, 39.701],
    [-104.95, 39.7],
]


def _cog(values: List[float], *, epsg=32613) -> bytes:
    return build_cog(
        width=_SIZE,
        height=_SIZE,
        tile_width=32,
        tile_height=32,
        bands=[values],
        dtype="float32",
        geotransform=_GT_UTM,
        epsg=epsg,
    )


def _ramp() -> List[float]:
    return [float(r * 100 + c) for r in range(_SIZE) for c in range(_SIZE)]


def _zones(ring) -> FeatureCollection:
    return FeatureCollection(
        features=[
            {
                "type": "Feature",
                "properties": {"zone_id": "box"},
                "geometry": {"type": "Polygon", "coordinates": [ring]},
            }
        ]
    )


def _utm_ring():
    t = Transformer.from_crs("EPSG:4326", "EPSG:32613", always_xy=True)
    return [list(t.transform(x, y)) for x, y in _RING_LONLAT]


async def _zonal_statistics(zones, *, crs=None, epsg=32613, reader=None):
    return await zonal_statistics(
        raster_href="s3://demo/B04.tif",
        zones=zones,
        crs=crs,
        reader=reader or RecordingByteRangeReader(_cog(_ramp(), epsg=epsg)),
    )


async def _zonal_band_math(zones, *, crs=None):
    nir = [3.0] * (_SIZE * _SIZE)
    red = [1.0] * (_SIZE * _SIZE)
    return await zonal_band_math(
        assets={"B08": "s3://demo/B08.tif", "B04": "s3://demo/B04.tif"},
        expression="(B08 - B04) / (B08 + B04)",
        zones=zones,
        crs=crs,
        readers={
            "B08": RecordingByteRangeReader(_cog(nir)),
            "B04": RecordingByteRangeReader(_cog(red)),
        },
    )


@pytest.mark.parametrize("tool", ["zonal_statistics", "zonal_band_math"])
async def test_lonlat_zone_without_crs_gets_hint(tool) -> None:
    """Criterion 3.4: a lon/lat zone on a UTM raster explains its no_data."""
    run = _zonal_statistics if tool == "zonal_statistics" else _zonal_band_math
    result = await run(_zones(_RING_LONLAT))
    assert result[0].no_data is True
    hint = result[0].hint
    assert hint is not None
    assert "EPSG:32613" in hint
    assert 'crs="EPSG:4326"' in hint
    assert "transform_crs" in hint
    assert '"hint":' in tool_result_to_text(result)


@pytest.mark.parametrize("tool", ["zonal_statistics", "zonal_band_math"])
async def test_zone_crs_transform_matches_utm_zone(tool) -> None:
    """Criterion 3.5: lon/lat zones with crs give the same stats as the UTM zone."""
    run = _zonal_statistics if tool == "zonal_statistics" else _zonal_band_math
    transformed = await run(_zones(_RING_LONLAT), crs="EPSG:4326")
    native = await run(_zones(_utm_ring()))
    assert transformed[0].no_data is False
    assert transformed[0].hint is None
    assert transformed[0].statistics == native[0].statistics
    # Pixel centers inside an ~86 x 111 m box at 10 m: about 8 x 11.
    assert 80 <= transformed[0].statistics["count"] <= 100


async def test_projected_zone_outside_raster_has_no_hint() -> None:
    """A projected zone that misses the raster keeps a bare no_data."""
    ring = [[600000, 4000000], [600100, 4000000], [600100, 4000100], [600000, 4000000]]
    result = await _zonal_statistics(_zones(ring))
    assert result[0].no_data is True
    assert result[0].hint is None
    assert '"hint"' not in tool_result_to_text(result)


async def test_lonlat_zone_on_geographic_raster_has_no_hint() -> None:
    """A lon/lat zone that misses a lon/lat raster is a genuine no_data."""
    geographic = build_cog(
        width=4, height=4, tile_width=4, tile_height=4, bands=[[1.0] * 16],
        dtype="float32", geotransform=(10.0, 0.25, 0.0, 50.0, 0.0, -0.25), epsg=4326,
    )
    result = await zonal_statistics(
        raster_href="s3://demo/geo.tif",
        zones=_zones(_RING_LONLAT),
        reader=RecordingByteRangeReader(geographic),
    )
    assert result[0].no_data is True
    assert result[0].hint is None


async def test_zone_crs_on_raster_without_geokeys_is_rejected() -> None:
    with pytest.raises(ValidationError) as exc:
        await _zonal_statistics(_zones(_RING_LONLAT), crs="EPSG:4326", epsg=None)
    assert "declares no EPSG code" in str(exc.value)
    assert exc.value.detail["parameter"] == "crs"


async def test_unknown_zone_crs_rejected_before_any_read() -> None:
    reader = RecordingByteRangeReader(_cog(_ramp()))
    with pytest.raises(ValidationError) as exc:
        await _zonal_statistics(_zones(_RING_LONLAT), crs="not-a-crs", reader=reader)
    assert exc.value.detail["parameter"] == "crs"
    assert reader.reads == []
