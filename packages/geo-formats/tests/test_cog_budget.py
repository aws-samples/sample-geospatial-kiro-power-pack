"""``to_cog`` streams the conversion and bounds the source's declared size.

The raster is copied with GDAL ``CreateCopy`` (``rasterio.shutil.copy``), so it
is never read into memory as a whole. A source whose header declares more than
``GEO_FORMATS_MAX_COG_VALUES`` values (width x height x bands, default
1,073,741,824) is refused before any pixel is read: a sparse GeoTIFF of about
50 KB can declare 1.6 billion pixels.
"""

from __future__ import annotations

import numpy as np
import pytest
import rasterio
import rasterio.io
import rasterio.shutil
from rasterio.transform import from_origin

from geo_common.errors import ValidationError
from geo_formats.cog import (
    DEFAULT_MAX_COG_VALUES,
    MAX_COG_VALUES_ENV,
    cog_value_budget,
    to_cog,
)
from geo_formats.server import GeoFormatsServer


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch) -> None:
    monkeypatch.delenv(MAX_COG_VALUES_ENV, raising=False)


def _write(path: str, *, width: int = 8, height: int = 8, count: int = 1) -> np.ndarray:
    data = (np.arange(width * height * count, dtype="uint16") % 997).reshape(count, height, width)
    with rasterio.open(
        path, "w", driver="GTiff", width=width, height=height, count=count,
        dtype="uint16", crs="EPSG:32613", transform=from_origin(500000, 4500000, 10, 10),
        nodata=0,
    ) as ds:
        ds.write(data)
    return data


def _write_sparse(path: str, *, size: int) -> None:
    with rasterio.open(
        path, "w", driver="GTiff", width=size, height=size, count=1, dtype="uint8",
        crs="EPSG:32613", transform=from_origin(500000, 4500000, 10, 10), tiled=True,
        blockxsize=512, blockysize=512, compress="deflate", sparse_ok=True,
    ):
        pass


@pytest.fixture
def no_copy(monkeypatch) -> None:
    def _fail(*args, **kwargs):
        raise AssertionError("rasterio.shutil.copy must not be called")

    monkeypatch.setattr(rasterio.shutil, "copy", _fail)


def test_conversion_does_not_read_the_raster_into_memory(tmp_path, monkeypatch) -> None:
    src, dst = str(tmp_path / "in.tif"), str(tmp_path / "out.tif")
    data = _write(src, width=600, height=700, count=2)

    def _no_read(self, *args, **kwargs):
        raise AssertionError("to_cog must not call DatasetReader.read")

    monkeypatch.setattr(rasterio.io.DatasetReader, "read", _no_read)
    result = to_cog(src, dst)
    monkeypatch.undo()

    assert result.detail["bands"] == 2 and result.detail["nodata"] == 0
    with rasterio.open(dst) as out:
        assert out.driver == "GTiff" and out.profile["tiled"]
        assert np.array_equal(out.read(), data)


def test_sparse_file_declaring_1_6_billion_values_is_refused(no_copy, tmp_path) -> None:
    src, dst = str(tmp_path / "sparse.tif"), tmp_path / "out.tif"
    _write_sparse(src, size=40000)
    assert (tmp_path / "sparse.tif").stat().st_size < 200_000
    with pytest.raises(ValidationError) as exc:
        to_cog(src, str(dst))
    message = str(exc.value)
    assert "40000 x 40000 pixels x 1 band(s) = 1,600,000,000 values" in message
    assert "over the limit of 1,073,741,824 (GEO_FORMATS_MAX_COG_VALUES)" in message
    assert exc.value.detail == {
        "parameter": "src_href",
        "values": 1_600_000_000,
        "max_values": DEFAULT_MAX_COG_VALUES,
        "setting": MAX_COG_VALUES_ENV,
    }
    assert not dst.exists()


def test_limit_counts_every_band(tmp_path) -> None:
    src = str(tmp_path / "in.tif")
    _write(src, width=8, height=8, count=2)  # 128 values
    to_cog(src, str(tmp_path / "ok.tif"), max_values=128)
    with pytest.raises(ValidationError) as exc:
        to_cog(src, str(tmp_path / "no.tif"), max_values=127)
    assert "8 x 8 pixels x 2 band(s) = 128 values, over the limit of 127" in str(exc.value)
    assert not (tmp_path / "no.tif").exists()


@pytest.mark.parametrize("bad", [0, -1, True, 2.5, "64"])
def test_invalid_max_values_argument(tmp_path, bad) -> None:
    src = str(tmp_path / "in.tif")
    _write(src)
    with pytest.raises(ValidationError) as exc:
        to_cog(src, str(tmp_path / "out.tif"), max_values=bad)
    assert exc.value.detail == {"parameter": "max_values"}


def test_budget_parsing() -> None:
    assert DEFAULT_MAX_COG_VALUES == 32768 * 32768
    assert 10980 * 10980 * 4 <= DEFAULT_MAX_COG_VALUES  # a 4-band Sentinel-2 tile fits
    assert cog_value_budget({}) == DEFAULT_MAX_COG_VALUES
    assert cog_value_budget({MAX_COG_VALUES_ENV: " "}) == DEFAULT_MAX_COG_VALUES
    assert cog_value_budget({MAX_COG_VALUES_ENV: "4096"}) == 4096


@pytest.mark.parametrize("raw", ["abc", "0", "-5", "1e9", "0x100"])
def test_bad_env_value_fails_server_startup(monkeypatch, raw: str) -> None:
    monkeypatch.setenv(MAX_COG_VALUES_ENV, raw)
    with pytest.raises(ValidationError) as exc:
        GeoFormatsServer()
    assert MAX_COG_VALUES_ENV in str(exc.value)


async def test_server_resolves_the_limit_once(monkeypatch, tmp_path) -> None:
    src = str(tmp_path / "in.tif")
    _write(src)  # 64 values
    monkeypatch.setenv(MAX_COG_VALUES_ENV, "63")
    server = GeoFormatsServer()
    monkeypatch.setenv(MAX_COG_VALUES_ENV, "1000000")  # later changes are ignored
    with pytest.raises(ValidationError) as exc:
        await server.to_cog(src_href=src, dst_href=str(tmp_path / "out.tif"))
    assert "over the limit of 63" in str(exc.value)
