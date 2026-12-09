"""``band_math`` across separate single-band files (issue 2).

On Earth Search every Sentinel-2 band is its own COG, so ``band_math`` with one
``asset_href`` could never see both NDVI bands. ``assets`` binds each token to
its own file and evaluates the expression per pixel over a shared grid.
"""

from __future__ import annotations

import math
from typing import List

import pytest

from _cogbuild import RecordingByteRangeReader, build_cog
from geo_common.errors import ValidationError
from geo_raster import CogReader, FeatureCollection, PixelWindow, band_math, zonal_band_math

# 4 x 4 grid, origin (0, 4), 1-unit pixels: covers x in [0, 4], y in [0, 4].
_GT = (0.0, 1.0, 0.0, 4.0, 0.0, -1.0)
_NDVI = "(B08 - B04) / (B08 + B04)"


def _single_band(values: List[float], *, geotransform=_GT, size: int = 4) -> bytes:
    return build_cog(
        width=size,
        height=size,
        tile_width=size,
        tile_height=size,
        bands=[values],
        dtype="float32",
        geotransform=geotransform,
    )


async def _tile_offsets(data: bytes) -> List[int]:
    meta = await CogReader(RecordingByteRangeReader(data), source_id="mem").open()
    return list(meta.tile_offsets)


def _whole_window_zone() -> FeatureCollection:
    return FeatureCollection(
        features=[
            {
                "type": "Feature",
                "properties": {"zone_id": "all"},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0], [0.0, 0.0]]],
                },
            }
        ]
    )


async def test_ndvi_from_two_files_matches_zonal_band_math() -> None:
    """Criterion 2.1: per-pixel NDVI from two files; its mean equals zonal_band_math."""
    nir = [float(10 + i) for i in range(16)]
    red = [float(1 + i % 5) for i in range(16)]
    nir[5], red[5] = 0.0, 0.0  # zero denominator -> masked (NaN)
    nir_cog, red_cog = _single_band(nir), _single_band(red)

    result = await band_math(
        assets={"B08": "s3://demo/B08.tif", "B04": "s3://demo/B04.tif"},
        expression=_NDVI,
        window={"bbox": [0.0, 0.0, 4.0, 4.0]},
        readers={"B08": RecordingByteRangeReader(nir_cog), "B04": RecordingByteRangeReader(red_cog)},
    )
    assert (result.width, result.height) == (4, 4)
    assert result.band_indices == [0]
    assert result.dtype == "float64"
    assert result.nodata is None
    values = result.band(0)
    for i in range(16):
        if i == 5:
            assert math.isnan(values[i])
        else:
            assert values[i] == pytest.approx((nir[i] - red[i]) / (nir[i] + red[i]))

    finite = [v for v in values if not math.isnan(v)]
    zonal = await zonal_band_math(
        assets={"B08": "s3://demo/B08.tif", "B04": "s3://demo/B04.tif"},
        expression=_NDVI,
        zones=_whole_window_zone(),
        readers={"B08": RecordingByteRangeReader(nir_cog), "B04": RecordingByteRangeReader(red_cog)},
    )
    assert zonal[0].statistics["count"] == pytest.approx(len(finite)) == 15
    assert zonal[0].statistics["mean"] == pytest.approx(sum(finite) / len(finite))


async def test_missing_band_in_single_band_file_names_assets_and_zonal_band_math() -> None:
    """Criterion 2.2: the single-file error points to assets and zonal_band_math."""
    data = _single_band([1.0] * 16)
    reader = RecordingByteRangeReader(data)
    with pytest.raises(ValidationError) as exc:
        await band_math(
            asset_href="s3://demo/B08.tif",
            expression=_NDVI,
            window=PixelWindow(col_off=0, row_off=0, width=2, height=2),
            reader=reader,
        )
    message = str(exc.value)
    assert "B04 refers to band 4 of this file, which has 1 band" in message
    assert 'assets={"B08": "<B08 href>", "B04": "<B04 href>"}' in message
    assert "zonal_band_math" in message
    assert exc.value.detail["parameter"] == "expression"
    assert not set(reader.fetched_offsets()) & set(await _tile_offsets(data))


async def test_mixed_resolution_assets_error_names_20m_workaround() -> None:
    """Criterion 2.3: 10 m + 20 m files raise the grid-mismatch error, before tile reads."""
    fine = _single_band([1.0] * 16)  # 4 x 4, 1-unit pixels ("10 m")
    coarse = _single_band([2.0] * 4, geotransform=(0.0, 2.0, 0.0, 4.0, 0.0, -2.0), size=2)
    fine_reader, coarse_reader = RecordingByteRangeReader(fine), RecordingByteRangeReader(coarse)
    with pytest.raises(ValidationError) as exc:
        await band_math(
            assets={"B11": "s3://demo/B11.tif", "B08": "s3://demo/B08.tif"},
            expression="(B11 - B08) / (B11 + B08)",
            window={"bbox": [0.0, 0.0, 4.0, 4.0]},
            readers={"B11": coarse_reader, "B08": fine_reader},
        )
    message = str(exc.value)
    assert "same pixel grid" in message
    assert "B11 resolved to 2x2, expected 4x4 like B8" in message
    for text in ("B8A", "B11", "B12", "B08", "does not resample"):
        assert text in message
    assert exc.value.detail["parameter"] == "assets"
    assert not set(fine_reader.fetched_offsets()) & set(await _tile_offsets(fine))
    assert not set(coarse_reader.fetched_offsets()) & set(await _tile_offsets(coarse))


async def test_misaligned_origin_assets_error_names_20m_workaround() -> None:
    """Same size but a shifted origin is also a grid mismatch."""
    a = _single_band([1.0] * 16)
    b = _single_band([1.0] * 16, geotransform=(0.5, 1.0, 0.0, 4.0, 0.0, -1.0))
    with pytest.raises(ValidationError) as exc:
        await band_math(
            assets={"B08": "s3://demo/B08.tif", "B04": "s3://demo/B04.tif"},
            expression=_NDVI,
            window=PixelWindow(col_off=0, row_off=0, width=2, height=2),
            readers={"B08": RecordingByteRangeReader(a), "B04": RecordingByteRangeReader(b)},
        )
    message = str(exc.value)
    assert "B8 does not align with B4" in message
    assert "B8A with B11 or B12" in message


async def test_exactly_one_of_asset_href_or_assets() -> None:
    """Criterion 2.5: neither or both is rejected, naming both parameters."""
    for kwargs in (
        {},
        {"asset_href": "s3://demo/B08.tif", "assets": {"B08": "s3://demo/B08.tif"}},
    ):
        with pytest.raises(ValidationError) as exc:
            await band_math(
                expression="B08 * 2",
                window=PixelWindow(col_off=0, row_off=0, width=1, height=1),
                **kwargs,
            )
        message = str(exc.value)
        assert "asset_href" in message and "assets" in message


async def test_b8a_token_accepted_in_assets_mode() -> None:
    """Criterion 2.5: B8A binds a file in assets mode (NDBI from B11 + B8A)."""
    swir = [float(20 + i) for i in range(16)]
    nir8a = [float(10 + i) for i in range(16)]
    result = await band_math(
        assets={"B11": "s3://demo/B11.tif", "B8A": "s3://demo/B8A.tif"},
        expression="(B11 - B8A) / (B11 + B8A)",
        window={"bbox": [0.0, 0.0, 4.0, 4.0]},
        readers={
            "B11": RecordingByteRangeReader(_single_band(swir)),
            "B8A": RecordingByteRangeReader(_single_band(nir8a)),
        },
    )
    for i, v in enumerate(result.band(0)):
        assert v == pytest.approx((swir[i] - nir8a[i]) / (swir[i] + nir8a[i]))


async def test_suffixed_token_rejected_in_single_file_mode() -> None:
    """Criterion 2.5: B8A in asset_href mode points to assets, before any read."""
    reader = RecordingByteRangeReader(_single_band([1.0] * 16))
    with pytest.raises(ValidationError) as exc:
        await band_math(
            asset_href="s3://demo/B11.tif",
            expression="(B1 - B8A) / (B1 + B8A)",
            window=PixelWindow(col_off=0, row_off=0, width=1, height=1),
            reader=reader,
        )
    message = str(exc.value)
    assert "B8A names a separate file" in message
    assert "assets=" in message
    assert reader.reads == []


async def test_assets_missing_token_rejected_before_any_read() -> None:
    reader = RecordingByteRangeReader(_single_band([1.0] * 16))
    with pytest.raises(ValidationError) as exc:
        await band_math(
            assets={"B08": "s3://demo/B08.tif"},
            expression=_NDVI,
            window=PixelWindow(col_off=0, row_off=0, width=1, height=1),
            readers={"B08": reader},
        )
    assert "B4" in str(exc.value)
    assert reader.reads == []


async def test_assets_nodata_pixels_are_nan() -> None:
    nir = [5.0] * 16
    nir[0] = -9999.0
    nir_cog = build_cog(
        width=4, height=4, tile_width=4, tile_height=4, bands=[nir],
        dtype="float32", nodata=-9999.0, geotransform=_GT,
    )
    result = await band_math(
        assets={"B08": "s3://demo/B08.tif", "B04": "s3://demo/B04.tif"},
        expression=_NDVI,
        window=PixelWindow(col_off=0, row_off=0, width=2, height=1),
        readers={
            "B08": RecordingByteRangeReader(nir_cog),
            "B04": RecordingByteRangeReader(_single_band([1.0] * 16)),
        },
    )
    first, second = result.band(0)
    assert math.isnan(first)
    assert second == pytest.approx(4.0 / 6.0)
