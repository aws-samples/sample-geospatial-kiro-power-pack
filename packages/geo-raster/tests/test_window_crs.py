"""Window CRS tests for ``read_window`` and ``band_math`` (issue 3, report defect 1).

``GeoWindow.crs`` used to be accepted and silently ignored. Now a window box is
in the file's CRS unless the window names its own ``crs``, in which case the
box is transformed. There is no default CRS: a lon/lat box without ``crs`` on a
projected file is rejected with an error naming the file's CRS and the fix.

The synthetic asset mirrors the Denver scene's geometry: EPSG:32613, 10 m
pixels, origin (504000, 4395000), 64 x 64 pixels in 32 x 32 tiles.
"""

from __future__ import annotations

from typing import List

import pytest

from _cogbuild import RecordingByteRangeReader, build_cog
from geo_common.errors import ValidationError
from geo_raster import CogReader, band_math, read_window

_GT_UTM = (504000.0, 10.0, 0.0, 4395000.0, 0.0, -10.0)
LONLAT_BOX = [-104.95, 39.7, -104.949, 39.701]
UTM_BOX = [504286.54, 4394462.21, 504372.34, 4394573.24]
_SIZE = 64


def _ramp() -> List[float]:
    return [float(r * 1000 + c) for r in range(_SIZE) for c in range(_SIZE)]


def _utm_cog(*, epsg=32613, values=None) -> bytes:
    return build_cog(
        width=_SIZE,
        height=_SIZE,
        tile_width=32,
        tile_height=32,
        bands=[values if values is not None else _ramp()],
        dtype="float32",
        geotransform=_GT_UTM,
        epsg=epsg,
    )


async def _tile_offsets(data: bytes) -> List[int]:
    meta = await CogReader(RecordingByteRangeReader(data), source_id="mem").open()
    return list(meta.tile_offsets)


async def test_lonlat_box_with_crs_returns_10x12() -> None:
    """Criterion 3.1: the issue's lon/lat box with crs=EPSG:4326 is 10 x 12 pixels."""
    result = await read_window(
        asset_href="s3://demo/B04.tif",
        window={"bbox": LONLAT_BOX, "crs": "EPSG:4326"},
        reader=RecordingByteRangeReader(_utm_cog()),
    )
    assert (result.width, result.height) == (10, 12)
    # Top-left pixel is column 28, row 42 of the asset.
    assert result.value(1, 0, 0) == pytest.approx(42 * 1000 + 28)


async def test_lonlat_box_without_crs_names_file_crs_and_transform_crs() -> None:
    """Criterion 3.2: without crs the error names EPSG:32613, crs and transform_crs."""
    data = _utm_cog()
    reader = RecordingByteRangeReader(data)
    with pytest.raises(ValidationError) as exc:
        await read_window(
            asset_href="s3://demo/B04.tif",
            window={"bbox": LONLAT_BOX},
            reader=reader,
        )
    message = str(exc.value)
    assert "EPSG:32613" in message
    assert '"crs": "EPSG:4326"' in message
    assert "transform_crs" in message
    assert exc.value.detail == {"parameter": "window", "asset_crs": "EPSG:32613"}
    assert not set(reader.fetched_offsets()) & set(await _tile_offsets(data))


async def test_utm_box_with_geographic_crs_is_rejected() -> None:
    """Criterion 3.3: a UTM box labelled EPSG:4326 does not silently succeed."""
    data = _utm_cog()
    reader = RecordingByteRangeReader(data)
    with pytest.raises(ValidationError) as exc:
        await read_window(
            asset_href="s3://demo/B04.tif",
            window={"bbox": UTM_BOX, "crs": "EPSG:4326"},
            reader=reader,
        )
    message = str(exc.value)
    assert "not valid in EPSG:4326" in message
    assert "EPSG:32613" in message
    assert not set(reader.fetched_offsets()) & set(await _tile_offsets(data))


async def test_no_crs_means_file_crs() -> None:
    """Criterion 3.6: without crs the box is in the file's CRS (no 4326 default)."""
    result = await read_window(
        asset_href="s3://demo/B04.tif",
        window={"bbox": UTM_BOX},
        reader=RecordingByteRangeReader(_utm_cog()),
    )
    assert (result.width, result.height) == (10, 12)
    assert result.value(1, 0, 0) == pytest.approx(42 * 1000 + 28)


async def test_crs_equal_to_file_crs_is_a_noop() -> None:
    result = await read_window(
        asset_href="s3://demo/B04.tif",
        window={"bbox": UTM_BOX, "crs": "EPSG:32613"},
        reader=RecordingByteRangeReader(_utm_cog()),
    )
    assert (result.width, result.height) == (10, 12)


async def test_crs_on_file_without_geokeys_is_rejected() -> None:
    """A file that declares no EPSG code can't take a window crs."""
    with pytest.raises(ValidationError) as exc:
        await read_window(
            asset_href="s3://demo/B04.tif",
            window={"bbox": LONLAT_BOX, "crs": "EPSG:4326"},
            reader=RecordingByteRangeReader(_utm_cog(epsg=None)),
        )
    assert "declares no EPSG code" in str(exc.value)


async def test_lonlat_box_on_projected_file_without_geokeys_still_explained() -> None:
    """No GeoKeys but a projected extent: the error still says lon/lat was passed."""
    with pytest.raises(ValidationError) as exc:
        await read_window(
            asset_href="s3://demo/B04.tif",
            window={"bbox": LONLAT_BOX},
            reader=RecordingByteRangeReader(_utm_cog(epsg=None)),
        )
    message = str(exc.value)
    assert "looks like longitude/latitude" in message
    assert "transform_crs" in message


async def test_unknown_window_crs_rejected_before_any_read() -> None:
    reader = RecordingByteRangeReader(_utm_cog())
    with pytest.raises(ValidationError) as exc:
        await read_window(
            asset_href="s3://demo/B04.tif",
            window={"bbox": LONLAT_BOX, "crs": "not-a-crs"},
            reader=reader,
        )
    assert exc.value.detail["parameter"] == "window"
    assert reader.reads == []


async def test_band_math_single_file_window_crs() -> None:
    """band_math windows honor crs the same way."""
    result = await band_math(
        asset_href="s3://demo/B04.tif",
        expression="B1 / 10",
        window={"bbox": LONLAT_BOX, "crs": "EPSG:4326"},
        reader=RecordingByteRangeReader(_utm_cog()),
    )
    assert (result.width, result.height) == (10, 12)
    assert result.value(0, 0, 0) == pytest.approx((42 * 1000 + 28) / 10)


async def test_band_math_assets_window_crs() -> None:
    """The assets form applies window.crs on every file."""
    nir = [2.0] * (_SIZE * _SIZE)
    red = [1.0] * (_SIZE * _SIZE)
    result = await band_math(
        assets={"B08": "s3://demo/B08.tif", "B04": "s3://demo/B04.tif"},
        expression="(B08 - B04) / (B08 + B04)",
        window={"bbox": LONLAT_BOX, "crs": "EPSG:4326"},
        readers={
            "B08": RecordingByteRangeReader(_utm_cog(values=nir)),
            "B04": RecordingByteRangeReader(_utm_cog(values=red)),
        },
    )
    assert (result.width, result.height) == (10, 12)
    assert all(v == pytest.approx(1.0 / 3.0) for v in result.band(0))
