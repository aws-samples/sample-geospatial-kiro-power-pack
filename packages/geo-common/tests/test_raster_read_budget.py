"""``read_raster_grid(max_values=...)``: the optional zone-window value cap (18-P1).

Over the cap the read stops after the header, before any tile is fetched. The
cap is opt-in: callers that pass nothing (geo-terrain) read as before.
"""

from __future__ import annotations

from typing import List

import pytest

from geo_common.cog import CogReader
from geo_common.errors import ValidationError
from geo_common.raster_read import read_raster_grid
from geo_common.testing import RecordingByteRangeReader, build_cog

_GT = (0.0, 1.0, 0.0, 2048.0, 0.0, -1.0)


class _ReachedTiles(Exception):
    """Raised by :class:`_StopAtTiles` when the first tile is requested."""


class _StopAtTiles(RecordingByteRangeReader):
    """Records reads and stops the call at the first tile read."""

    def __init__(self, data: bytes, tile_offsets: List[int]) -> None:
        super().__init__(data)
        self._tiles = set(tile_offsets)

    async def read_range(self, offset: int, length: int) -> bytes:
        if offset in self._tiles:
            raise _ReachedTiles(offset)
        return await super().read_range(offset, length)


def _header_only() -> bytes:
    return build_cog(
        width=2048, height=2048, tile_width=1024, tile_height=1024,
        bands=[[]], dtype="uint16", geotransform=_GT, header_only=True,
    )


def _small(size: int = 20) -> bytes:
    return build_cog(
        width=size, height=size, tile_width=16, tile_height=16,
        bands=[[float(i) for i in range(size * size)]], dtype="float32",
        geotransform=(0.0, 1.0, 0.0, float(size), 0.0, -1.0),
    )


async def _tile_offsets(data: bytes) -> List[int]:
    meta = await CogReader(RecordingByteRangeReader(data), source_id="mem").open()
    return list(meta.tile_offsets)


async def test_over_limit_raises_with_header_reads_only() -> None:
    data = _header_only()
    reader = RecordingByteRangeReader(data)
    with pytest.raises(ValidationError) as exc:
        await read_raster_grid(
            raster_href="s3://demo/b.tif",
            window_bbox=(0.0, 48.0, 2000.0, 2048.0),
            reader=reader,
            max_values=1_000_000,
            budget_name="GEO_TEST_MAX_ZONAL_VALUES",
        )
    message = str(exc.value)
    assert "zone window is 2000 x 2000 pixels = 4,000,000 values" in message
    assert "over the limit of 1,000,000 (GEO_TEST_MAX_ZONAL_VALUES)" in message
    assert "split the zones" in message
    assert exc.value.detail == {
        "parameter": "zones",
        "values": 4_000_000,
        "max_values": 1_000_000,
        "width": 2000,
        "height": 2000,
    }
    assert not set(reader.fetched_offsets()) & set(await _tile_offsets(data))


async def test_at_limit_reads_and_one_under_refuses() -> None:
    data = _small()
    grid = await read_raster_grid(
        raster_href="s3://demo/b.tif", reader=RecordingByteRangeReader(data), max_values=400
    )
    assert (grid.width, grid.height) == (20, 20)
    assert grid.values == [float(i) for i in range(400)]
    with pytest.raises(ValidationError):
        await read_raster_grid(
            raster_href="s3://demo/b.tif", reader=RecordingByteRangeReader(data), max_values=399
        )


async def test_no_limit_keeps_todays_behavior() -> None:
    grid = await read_raster_grid(raster_href="s3://demo/b.tif", reader=RecordingByteRangeReader(_small()))
    assert len(grid.values) == 400
    # A large window with no cap goes on to read tiles.
    data = _header_only()
    with pytest.raises(_ReachedTiles):
        await read_raster_grid(
            raster_href="s3://demo/b.tif",
            reader=_StopAtTiles(data, await _tile_offsets(data)),
        )
