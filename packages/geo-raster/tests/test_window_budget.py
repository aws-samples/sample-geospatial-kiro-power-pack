"""Value-budget tests for ``read_window`` and ``band_math`` (issue 1).

A window may return at most 262,144 values by default (width x height x bands
for ``read_window``; width x height for ``band_math``), overridable with
``GEO_RASTER_MAX_WINDOW_VALUES``. Over the budget the call raises a
``ValidationError`` after resolving the window and before reading any tile.
"""

from __future__ import annotations

from typing import List

import pytest

from _cogbuild import RecordingByteRangeReader, build_cog
from geo_common.errors import ValidationError
from geo_raster import CogReader, PixelWindow, band_math, read_window
from geo_raster.window_reader import (
    DEFAULT_MAX_WINDOW_VALUES,
    MAX_WINDOW_VALUES_ENV,
    window_value_budget,
)

_GT = (0.0, 1.0, 0.0, 2048.0, 0.0, -1.0)


def _header_only(*, bands: int = 1) -> bytes:
    """A 2048 x 2048 COG with a valid tile index but no pixel data."""
    return build_cog(
        width=2048,
        height=2048,
        tile_width=1024,
        tile_height=1024,
        bands=[[]] * bands,
        dtype="uint16",
        geotransform=_GT,
        header_only=True,
    )


def _multiband(width: int = 16, height: int = 16, bands: int = 3) -> bytes:
    return build_cog(
        width=width,
        height=height,
        tile_width=16,
        tile_height=16,
        bands=[[float(b * 100 + i % 50) for i in range(width * height)] for b in range(bands)],
        dtype="float32",
    )


async def _tile_offsets(data: bytes) -> List[int]:
    meta = await CogReader(RecordingByteRangeReader(data), source_id="mem").open()
    return list(meta.tile_offsets)


async def test_2000x2000_window_rejected_before_any_tile_read() -> None:
    """Criterion 1.1: the error comes before any tile request, with the counts."""
    data = _header_only()
    reader = RecordingByteRangeReader(data)
    with pytest.raises(ValidationError) as exc:
        await read_window(
            asset_href="s3://demo/B04.tif",
            window=PixelWindow(col_off=0, row_off=0, width=2000, height=2000),
            reader=reader,
        )
    message = str(exc.value)
    assert "2000 x 2000 pixels x 1 band = 4,000,000 values" in message
    assert "262,144" in message
    assert MAX_WINDOW_VALUES_ENV in message
    assert "zonal_statistics" in message and "zonal_band_math" in message
    assert "max_size" not in message
    assert exc.value.detail["parameter"] == "window"
    assert exc.value.detail["values"] == 4_000_000
    assert exc.value.detail["max_values"] == DEFAULT_MAX_WINDOW_VALUES == 262_144
    assert not set(reader.fetched_offsets()) & set(await _tile_offsets(data))


async def test_multiband_window_at_budget_passes_and_one_over_fails() -> None:
    """Criterion 1.2: the budget counts width x height x bands returned."""
    data = _multiband()  # 16 x 16 x 3 bands = 768 values
    result = await read_window(
        asset_href="s3://demo/rgb.tif",
        window=PixelWindow(col_off=0, row_off=0, width=16, height=16),
        reader=RecordingByteRangeReader(data),
        max_values=768,
    )
    assert result.band_indices == [1, 2, 3]
    assert len(result.data) == 3 and all(len(b) == 256 for b in result.data)

    reader = RecordingByteRangeReader(data)
    with pytest.raises(ValidationError) as exc:
        await read_window(
            asset_href="s3://demo/rgb.tif",
            window=PixelWindow(col_off=0, row_off=0, width=16, height=16),
            reader=reader,
            max_values=767,
        )
    assert "16 x 16 pixels x 3 bands = 768 values" in str(exc.value)
    assert not set(reader.fetched_offsets()) & set(await _tile_offsets(data))

    # Selecting one band charges one band.
    one = await read_window(
        asset_href="s3://demo/rgb.tif",
        window=PixelWindow(col_off=0, row_off=0, width=16, height=16),
        bands=[2],
        reader=RecordingByteRangeReader(data),
        max_values=256,
    )
    assert one.band_indices == [2]


async def test_band_math_budget_counts_output_values() -> None:
    """Criterion 1.3: band_math charges its one output band, not its inputs."""
    data = _multiband(bands=2)
    result = await band_math(
        asset_href="s3://demo/scene.tif",
        expression="(B2 - B1) / (B2 + B1)",
        window=PixelWindow(col_off=0, row_off=0, width=16, height=16),
        reader=RecordingByteRangeReader(data),
        max_values=256,  # two input bands would be 512
    )
    assert (result.width, result.height) == (16, 16)

    reader = RecordingByteRangeReader(data)
    with pytest.raises(ValidationError) as exc:
        await band_math(
            asset_href="s3://demo/scene.tif",
            expression="(B2 - B1) / (B2 + B1)",
            window=PixelWindow(col_off=0, row_off=0, width=16, height=16),
            reader=reader,
            max_values=255,
        )
    message = str(exc.value)
    assert "16 x 16 pixels x 1 output band = 256 values" in message
    assert "zonal_band_math" in message
    assert not set(reader.fetched_offsets()) & set(await _tile_offsets(data))


async def test_band_math_default_budget_rejects_2000x2000() -> None:
    data = _header_only(bands=2)
    reader = RecordingByteRangeReader(data)
    with pytest.raises(ValidationError) as exc:
        await band_math(
            asset_href="s3://demo/scene.tif",
            expression="B2 - B1",
            window=PixelWindow(col_off=0, row_off=0, width=2000, height=2000),
            reader=reader,
        )
    assert "4,000,000 values, over the limit of 262,144" in str(exc.value)
    assert not set(reader.fetched_offsets()) & set(await _tile_offsets(data))


async def test_band_math_assets_budget_before_tile_reads() -> None:
    """Criterion 1.3: the assets form is checked before reading any file's tiles."""
    nir_data, red_data = _header_only(), _header_only()
    nir, red = RecordingByteRangeReader(nir_data), RecordingByteRangeReader(red_data)
    with pytest.raises(ValidationError) as exc:
        await band_math(
            assets={"B08": "s3://demo/B08.tif", "B04": "s3://demo/B04.tif"},
            expression="(B08 - B04) / (B08 + B04)",
            window=PixelWindow(col_off=0, row_off=0, width=2000, height=2000),
            readers={"B08": nir, "B04": red},
        )
    assert "2000 x 2000 pixels x 1 output band = 4,000,000 values" in str(exc.value)
    tiles = set(await _tile_offsets(nir_data))
    assert not set(nir.fetched_offsets()) & tiles
    assert not set(red.fetched_offsets()) & tiles


def test_window_value_budget_parsing() -> None:
    assert window_value_budget({}) == 262_144
    assert window_value_budget({MAX_WINDOW_VALUES_ENV: ""}) == 262_144
    assert window_value_budget({MAX_WINDOW_VALUES_ENV: " 1000 "}) == 1000


@pytest.mark.parametrize("raw", ["abc", "0", "-5", "1.5", "1e6"])
def test_window_value_budget_rejects_malformed(raw) -> None:
    with pytest.raises(ValidationError) as exc:
        window_value_budget({MAX_WINDOW_VALUES_ENV: raw})
    assert MAX_WINDOW_VALUES_ENV in str(exc.value)
    assert exc.value.detail == {"parameter": MAX_WINDOW_VALUES_ENV}


async def test_env_override_applies_to_module_calls(monkeypatch) -> None:
    """Criterion 1.5 (module part): max_values=None reads the variable."""
    monkeypatch.setenv(MAX_WINDOW_VALUES_ENV, "100")
    data = _multiband(bands=1)
    ok = await read_window(
        asset_href="s3://demo/b.tif",
        window=PixelWindow(col_off=0, row_off=0, width=10, height=10),
        reader=RecordingByteRangeReader(data),
    )
    assert (ok.width, ok.height) == (10, 10)
    with pytest.raises(ValidationError) as exc:
        await read_window(
            asset_href="s3://demo/b.tif",
            window=PixelWindow(col_off=0, row_off=0, width=11, height=10),
            reader=RecordingByteRangeReader(data),
        )
    assert "over the limit of 100" in str(exc.value)


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
async def test_invalid_max_values_argument(value) -> None:
    with pytest.raises(ValidationError) as exc:
        await read_window(
            asset_href="s3://demo/b.tif",
            window=PixelWindow(col_off=0, row_off=0, width=1, height=1),
            reader=RecordingByteRangeReader(_multiband(bands=1)),
            max_values=value,
        )
    assert exc.value.detail["parameter"] == "max_values"
