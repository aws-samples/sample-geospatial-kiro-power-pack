"""Zonal value budget for ``zonal_statistics`` and ``zonal_band_math`` (18-P1).

The union window of the zones may hold at most 4,194,304 pixels by default,
overridable with ``GEO_RASTER_MAX_ZONAL_VALUES``. Over the budget the call
raises a ``ValidationError`` after the header reads and before any tile read.
"""

from __future__ import annotations

from typing import List

import pytest

from _cogbuild import RecordingByteRangeReader, build_cog
from geo_common.errors import ValidationError
from geo_raster import CogReader, FeatureCollection, GeoRasterServer, zonal_band_math, zonal_statistics
from geo_raster.window_reader import (
    DEFAULT_MAX_ZONAL_VALUES,
    MAX_ZONAL_VALUES_ENV,
    zonal_value_budget,
)

#: A Sentinel-2-sized tile in UTM 13N: 10980 x 10980 pixels of 10 m.
_GT = (499980.0, 10.0, 0.0, 4500000.0, 0.0, -10.0)
_SIZE = 10980
_NDVI = "(B08 - B04) / (B08 + B04)"


@pytest.fixture(autouse=True)
def _default_budget(monkeypatch) -> None:
    monkeypatch.delenv(MAX_ZONAL_VALUES_ENV, raising=False)


class _ReachedTiles(Exception):
    """Raised by :class:`_StopAtTiles` at the first tile read."""


class _StopAtTiles(RecordingByteRangeReader):
    def __init__(self, data: bytes, tile_offsets: List[int]) -> None:
        super().__init__(data)
        self._tiles = set(tile_offsets)

    async def read_range(self, offset: int, length: int) -> bytes:
        if offset in self._tiles:
            raise _ReachedTiles(offset)
        return await super().read_range(offset, length)


def _scene() -> bytes:
    return build_cog(
        width=_SIZE,
        height=_SIZE,
        tile_width=1024,
        tile_height=1024,
        bands=[[]],
        dtype="uint16",
        geotransform=_GT,
        epsg=32613,
        header_only=True,
    )


async def _tile_offsets(data: bytes) -> List[int]:
    meta = await CogReader(RecordingByteRangeReader(data), source_id="mem").open()
    return list(meta.tile_offsets)


def _box(min_x: float, min_y: float, max_x: float, max_y: float) -> FeatureCollection:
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


#: The whole scene: 10980 x 10980 = 120,560,400 pixels.
_WHOLE_SCENE = _box(499980.0, 4390200.0, 609780.0, 4500000.0)
#: A Lab-08-sized union: 1156 x 1000 pixels.
_LAB08 = _box(500000.0, 4400000.0, 511560.0, 4410000.0)
#: A 20 x 20 pixel window.
_SMALL = _box(500000.0, 4499000.0, 500200.0, 4499200.0)


def _assert_budget_error(exc: ValidationError, *, values: int, limit: int) -> None:
    message = str(exc)
    assert f"= {values:,} values, over the limit of {limit:,}" in message
    assert MAX_ZONAL_VALUES_ENV in message
    assert "split the zones" in message
    assert exc.detail["parameter"] == "zones"
    assert exc.detail["values"] == values and exc.detail["max_values"] == limit


@pytest.mark.parametrize("crs", [None, "EPSG:32613"])
async def test_zonal_statistics_whole_scene_rejected_with_header_reads_only(crs) -> None:
    data = _scene()
    reader = RecordingByteRangeReader(data)
    with pytest.raises(ValidationError) as exc:
        await zonal_statistics(
            raster_href="s3://demo/B04.tif", zones=_WHOLE_SCENE, reader=reader, crs=crs
        )
    _assert_budget_error(exc.value, values=120_560_400, limit=DEFAULT_MAX_ZONAL_VALUES)
    assert "10980 x 10980 pixels" in str(exc.value)
    assert not set(reader.fetched_offsets()) & set(await _tile_offsets(data))


async def test_zonal_band_math_whole_scene_rejected_with_header_reads_only() -> None:
    data = _scene()
    nir, red = RecordingByteRangeReader(data), RecordingByteRangeReader(data)
    with pytest.raises(ValidationError) as exc:
        await zonal_band_math(
            assets={"B08": "s3://demo/B08.tif", "B04": "s3://demo/B04.tif"},
            expression=_NDVI,
            zones=_WHOLE_SCENE,
            readers={"B08": nir, "B04": red},
        )
    _assert_budget_error(exc.value, values=120_560_400, limit=DEFAULT_MAX_ZONAL_VALUES)
    tiles = set(await _tile_offsets(data))
    assert not set(nir.fetched_offsets()) & tiles
    assert not set(red.fetched_offsets()) & tiles


async def test_lab08_sized_union_is_under_the_default() -> None:
    assert 1156 * 1000 <= DEFAULT_MAX_ZONAL_VALUES == 4_194_304
    data = _scene()
    tiles = await _tile_offsets(data)
    with pytest.raises(_ReachedTiles):
        await zonal_statistics(
            raster_href="s3://demo/B04.tif", zones=_LAB08, reader=_StopAtTiles(data, tiles)
        )
    with pytest.raises(_ReachedTiles):
        await zonal_band_math(
            assets={"B08": "s3://demo/B08.tif", "B04": "s3://demo/B04.tif"},
            expression=_NDVI,
            zones=_LAB08,
            readers={"B08": _StopAtTiles(data, tiles), "B04": _StopAtTiles(data, tiles)},
        )


#: Exactly the default budget: 2048 x 2048 pixels (a 20.48 km square).
_AT_BUDGET = _box(500000.0, 4400000.0, 520480.0, 4420480.0)
#: The Denver workshop AOI's size at 10 m: 4360 x 3330 pixels (43.6 x 33.3 km).
_DENVER_AOI = _box(500000.0, 4400000.0, 543600.0, 4433300.0)


async def test_default_budget_admits_2048_square_and_refuses_denver_aoi() -> None:
    data = _scene()
    tiles = await _tile_offsets(data)
    with pytest.raises(_ReachedTiles):
        await zonal_statistics(
            raster_href="s3://demo/B04.tif",
            zones=_AT_BUDGET,
            reader=_StopAtTiles(data, tiles),
        )
    reader = RecordingByteRangeReader(data)
    with pytest.raises(ValidationError) as exc:
        await zonal_statistics(
            raster_href="s3://demo/B04.tif", zones=_DENVER_AOI, reader=reader
        )
    _assert_budget_error(exc.value, values=14_518_800, limit=4_194_304)
    assert not set(reader.fetched_offsets()) & set(tiles)


async def test_explicit_max_values_rejects_20x20_for_both_tools() -> None:
    data = _scene()
    with pytest.raises(ValidationError) as exc:
        await zonal_statistics(
            raster_href="s3://demo/B04.tif",
            zones=_SMALL,
            reader=RecordingByteRangeReader(data),
            max_values=100,
        )
    _assert_budget_error(exc.value, values=400, limit=100)
    assert "20 x 20 pixels" in str(exc.value)
    with pytest.raises(ValidationError) as exc:
        await zonal_band_math(
            assets={"B08": "s3://demo/B08.tif", "B04": "s3://demo/B04.tif"},
            expression=_NDVI,
            zones=_SMALL,
            readers={"B08": RecordingByteRangeReader(data), "B04": RecordingByteRangeReader(data)},
            max_values=100,
        )
    _assert_budget_error(exc.value, values=400, limit=100)


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
async def test_invalid_max_values_argument(value) -> None:
    with pytest.raises(ValidationError) as exc:
        await zonal_statistics(
            raster_href="s3://demo/B04.tif",
            zones=_SMALL,
            reader=RecordingByteRangeReader(_scene()),
            max_values=value,
        )
    assert exc.value.detail["parameter"] == "max_values"


def test_zonal_value_budget_parsing() -> None:
    assert zonal_value_budget({}) == 4_194_304
    assert zonal_value_budget({MAX_ZONAL_VALUES_ENV: " "}) == 4_194_304
    assert zonal_value_budget({MAX_ZONAL_VALUES_ENV: "4096"}) == 4096


@pytest.mark.parametrize("raw", ["abc", "0"])
def test_bad_env_value_fails_server_construction(raw, monkeypatch) -> None:
    monkeypatch.setenv(MAX_ZONAL_VALUES_ENV, raw)
    with pytest.raises(ValidationError) as exc:
        GeoRasterServer()
    assert MAX_ZONAL_VALUES_ENV in str(exc.value)
    assert exc.value.detail == {"parameter": MAX_ZONAL_VALUES_ENV}


async def test_server_resolves_the_budget_once(monkeypatch) -> None:
    monkeypatch.setenv(MAX_ZONAL_VALUES_ENV, "100")
    server = GeoRasterServer()
    assert server.max_zonal_values == 100
    monkeypatch.setenv(MAX_ZONAL_VALUES_ENV, "1000000")  # later changes are ignored
    with pytest.raises(ValidationError) as exc:
        await server.zonal_statistics(
            raster_href="s3://demo/B04.tif", zones=_SMALL, reader=RecordingByteRangeReader(_scene())
        )
    _assert_budget_error(exc.value, values=400, limit=100)
    assert GeoRasterServer(max_zonal_values=500).max_zonal_values == 500
    await server.aclose()
