"""Which sources and outputs ``to_cog`` and ``to_geoparquet`` read and write.

The conversion tools apply the same href rules as ``validate_format``
(security review 0-P1): regular local files, anonymous ``s3://`` unless the
operator opts in, ``http(s)://`` through the address guard with a size cap,
and nothing else. Outputs must be a local path (an existing one a regular
file) or ``s3://<bucket>/<key>``.

Offline: S3 is a fake ``pyarrow.fs`` filesystem, HTTP goes through
``httpx.MockTransport``. The GDAL content test runs a recording HTTP server on
127.0.0.1 so it can prove GDAL sends no request of its own.
"""

from __future__ import annotations

import http.server
import io
import json
import os
import threading
from typing import Any, Dict, List

import httpx
import numpy as np
import pyarrow.fs as pafs
import pytest
import rasterio
from rasterio.transform import from_origin

from geo_common.errors import ValidationError
from geo_formats._netguard import (
    ALLOW_PRIVATE_HOSTS_ENV,
    BlockedAddressError,
    ResponseTooLargeError,
)
from geo_formats.cog import SOURCE_DRIVERS, to_cog
from geo_formats.geoparquet import to_geoparquet
from geo_formats.hrefs import (
    MAX_DOWNLOAD_BYTES_ENV,
    USE_AWS_CREDENTIALS_ENV,
    HrefPolicy,
    classify_destination,
)
from geo_formats.server import GeoFormatsServer


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch) -> None:
    for name in (ALLOW_PRIVATE_HOSTS_ENV, MAX_DOWNLOAD_BYTES_ENV, USE_AWS_CREDENTIALS_ENV):
        monkeypatch.delenv(name, raising=False)
    for name in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def temp_dir(tmp_path, monkeypatch):
    import tempfile

    target = tmp_path / "downloads"
    target.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(target))
    return target


def _leftovers(directory) -> List[str]:
    return [p.name for p in directory.iterdir()]


def _write_tif(path: str) -> None:
    data = np.arange(64, dtype="uint8").reshape(1, 8, 8)
    with rasterio.open(
        path, "w", driver="GTiff", width=8, height=8, count=1, dtype="uint8",
        crs="EPSG:4326", transform=from_origin(0, 8, 1, 1),
    ) as ds:
        ds.write(data)


def _tif_bytes(tmp_path) -> bytes:
    path = str(tmp_path / "source.tif")
    _write_tif(path)
    with open(path, "rb") as fh:
        return fh.read()


_FC = {
    "type": "FeatureCollection",
    "features": [
        {
            "type": "Feature",
            "properties": {"name": "a"},
            "geometry": {"type": "Point", "coordinates": [1.0, 2.0]},
        }
    ],
}


@pytest.fixture
def no_rasterio(monkeypatch) -> None:
    def _fail(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("rasterio.open must not be called")

    monkeypatch.setattr(rasterio, "open", _fail)


# ---------------------------------------------------------------------------
# Sources: schemes and local files
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("href", ["gs://b/x.tif", "az://c/x.tif", "zip+https://h/x.zip"])
def test_to_cog_refuses_other_schemes(no_rasterio, tmp_path, href: str) -> None:
    with pytest.raises(ValidationError) as exc:
        to_cog(href, str(tmp_path / "out.tif"))
    assert "src_href must be a local file path" in str(exc.value)
    assert exc.value.detail["parameter"] == "src_href"


def test_to_cog_does_not_open_a_fifo(no_rasterio, tmp_path) -> None:
    fifo = tmp_path / "pipe.tif"
    os.mkfifo(fifo)
    with pytest.raises(ValidationError) as exc:
        to_cog(str(fifo), str(tmp_path / "out.tif"))
    assert "not a regular file" in str(exc.value)


def test_to_cog_does_not_open_gdal_virtual_paths(no_rasterio, tmp_path) -> None:
    with pytest.raises(ValidationError) as exc:
        to_cog("/vsicurl/http://169.254.169.254/x.tif", str(tmp_path / "out.tif"))
    assert "no such file" in str(exc.value)


def test_to_geoparquet_does_not_open_a_fifo(tmp_path) -> None:
    fifo = tmp_path / "pipe.geojson"
    os.mkfifo(fifo)
    with pytest.raises(ValidationError) as exc:
        to_geoparquet(str(fifo), str(tmp_path / "out.parquet"))
    assert "not a regular file" in str(exc.value)
    assert exc.value.detail["parameter"] == "src"


class _Recorder(http.server.BaseHTTPRequestHandler):
    requests: List[str] = []

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        _Recorder.requests.append(self.path)
        self.send_response(404)
        self.end_headers()

    do_HEAD = do_GET

    def log_message(self, *args: Any) -> None:
        pass


def test_to_cog_does_not_let_gdal_follow_urls_in_a_vrt(tmp_path) -> None:
    """A VRT names a URL GDAL would fetch itself; it is never opened as one."""
    assert "VRT" not in SOURCE_DRIVERS
    _Recorder.requests = []
    server = http.server.HTTPServer(("127.0.0.1", 0), _Recorder)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = "http://127.0.0.1:%d/latest/meta-data/x.tif" % server.server_port
        vrt = tmp_path / "remote.vrt"
        vrt.write_text(
            '<VRTDataset rasterXSize="8" rasterYSize="8">'
            '<VRTRasterBand dataType="Byte" band="1"><SimpleSource>'
            "<SourceFilename>/vsicurl/%s</SourceFilename><SourceBand>1</SourceBand>"
            "</SimpleSource></VRTRasterBand></VRTDataset>" % url
        )
        with pytest.raises(ValidationError) as exc:
            to_cog(str(vrt), str(tmp_path / "out.tif"))
    finally:
        server.shutdown()
        thread.join()
    assert "not recognized" in str(exc.value)
    assert "to_cog reads GTiff" in str(exc.value)
    assert _Recorder.requests == []
    assert not (tmp_path / "out.tif").exists()


def test_to_cog_still_converts_a_png(tmp_path) -> None:
    src = str(tmp_path / "in.png")
    with rasterio.open(src, "w", driver="PNG", width=8, height=8, count=1, dtype="uint8") as ds:
        ds.write(np.full((1, 8, 8), 7, dtype="uint8"))
    result = to_cog(src, str(tmp_path / "out.tif"))
    assert result.fmt == "COG"
    with rasterio.open(str(tmp_path / "out.tif")) as ds:
        assert int(ds.read(1)[0, 0]) == 7


# ---------------------------------------------------------------------------
# Sources: http(s) through the guard
# ---------------------------------------------------------------------------


def test_to_cog_downloads_http_source_and_removes_the_copy(tmp_path, temp_dir) -> None:
    body = _tif_bytes(tmp_path)
    seen: List[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(200, content=body)

    dst = str(tmp_path / "out.tif")
    result = to_cog(
        "https://data.example.com/scene.tif",
        dst,
        policy=HrefPolicy(),
        transport=httpx.MockTransport(handler),
    )
    assert seen == ["https://data.example.com/scene.tif"]
    assert result.fmt == "COG" and os.path.exists(dst)
    assert _leftovers(temp_dir) == []


def test_to_cog_http_404_is_validation_error(tmp_path, temp_dir) -> None:
    with pytest.raises(ValidationError) as exc:
        to_cog(
            "https://data.example.com/missing.tif",
            str(tmp_path / "out.tif"),
            policy=HrefPolicy(),
            transport=httpx.MockTransport(lambda r: httpx.Response(404)),
        )
    assert "could not download data.example.com: HTTP 404" in str(exc.value)
    assert _leftovers(temp_dir) == []


def test_to_cog_http_source_over_cap_raises(tmp_path, temp_dir) -> None:
    with pytest.raises(ResponseTooLargeError):
        to_cog(
            "https://data.example.com/big.tif",
            str(tmp_path / "out.tif"),
            policy=HrefPolicy(max_download_bytes=1024),
            transport=httpx.MockTransport(lambda r: httpx.Response(200, content=b"x" * 4096)),
        )
    assert _leftovers(temp_dir) == []


async def test_server_to_cog_refuses_loopback(no_rasterio, tmp_path) -> None:
    with pytest.raises(BlockedAddressError) as exc:
        await GeoFormatsServer().to_cog(
            src_href="http://127.0.0.1:9/x.tif", dst_href=str(tmp_path / "o.tif")
        )
    assert exc.value.detail["kind"] == "loopback"


async def test_server_to_geoparquet_refuses_metadata_address(tmp_path) -> None:
    with pytest.raises(BlockedAddressError) as exc:
        await GeoFormatsServer().to_geoparquet(
            src="http://169.254.169.254/latest/x.geojson",
            dst_href=str(tmp_path / "o.parquet"),
        )
    assert exc.value.detail["kind"] == "link-local"
    assert not (tmp_path / "o.parquet").exists()


def test_to_geoparquet_downloads_http_geojson(tmp_path, temp_dir) -> None:
    payload = json.dumps(_FC).encode("utf-8")
    dst = str(tmp_path / "out.parquet")
    result = to_geoparquet(
        "https://data.example.com/points.geojson?sig=abc",
        dst,
        policy=HrefPolicy(),
        transport=httpx.MockTransport(lambda r: httpx.Response(200, content=payload)),
    )
    assert result.detail["feature_count"] == 1
    assert _leftovers(temp_dir) == []


# ---------------------------------------------------------------------------
# Sources: s3 anonymous by default
# ---------------------------------------------------------------------------


class _FakeS3:
    """Records how S3 is opened and serves one object."""

    def __init__(self, monkeypatch, body: bytes) -> None:
        self.filesystems: List[Dict[str, Any]] = []
        self.reads: List[str] = []
        self.body = body
        recorder = self

        class _Info:
            def __init__(self, size: int) -> None:
                self.type = pafs.FileType.File
                self.size = size

        class _FS:
            def get_file_info(self, path: str) -> _Info:
                return _Info(len(recorder.body))

            def open_input_stream(self, path: str):
                recorder.reads.append(path)
                return io.BytesIO(recorder.body)

        def _fs(**kwargs: Any) -> _FS:
            recorder.filesystems.append(kwargs)
            return _FS()

        monkeypatch.setattr(pafs, "S3FileSystem", _fs)
        monkeypatch.setattr(pafs, "resolve_s3_region", lambda bucket: "us-west-2")


def test_to_cog_reads_s3_anonymously(monkeypatch, tmp_path, temp_dir) -> None:
    s3 = _FakeS3(monkeypatch, _tif_bytes(tmp_path))
    result = to_cog("s3://bucket/dir/scene.tif", str(tmp_path / "out.tif"), policy=HrefPolicy())
    assert result.fmt == "COG"
    assert s3.filesystems == [{"anonymous": True, "region": "us-west-2"}]
    assert s3.reads == ["bucket/dir/scene.tif"]
    assert _leftovers(temp_dir) == []


def test_to_geoparquet_reads_s3_with_credentials_only_on_opt_in(monkeypatch, tmp_path) -> None:
    s3 = _FakeS3(monkeypatch, json.dumps(_FC).encode("utf-8"))
    to_geoparquet(
        "s3://bucket/points.geojson",
        str(tmp_path / "out.parquet"),
        policy=HrefPolicy(use_aws_credentials=True),
    )
    assert s3.filesystems == [{"region": "us-west-2"}]


def test_s3_source_over_cap_is_refused_before_reading(monkeypatch, tmp_path) -> None:
    s3 = _FakeS3(monkeypatch, b"x" * 4096)
    with pytest.raises(ResponseTooLargeError) as exc:
        to_cog(
            "s3://bucket/big.tif",
            str(tmp_path / "out.tif"),
            policy=HrefPolicy(max_download_bytes=1024),
        )
    assert MAX_DOWNLOAD_BYTES_ENV in str(exc.value)
    assert s3.reads == []


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------


def test_to_cog_refuses_a_fifo_destination(tmp_path) -> None:
    src = str(tmp_path / "in.tif")
    _write_tif(src)
    fifo = tmp_path / "out.tif"
    os.mkfifo(fifo)
    with pytest.raises(ValidationError) as exc:
        to_cog(src, str(fifo))
    assert "exists and is not a regular file" in str(exc.value)
    assert exc.value.detail["parameter"] == "dst_href"


def test_to_geoparquet_refuses_a_device_destination(tmp_path) -> None:
    with pytest.raises(ValidationError) as exc:
        to_geoparquet(_FC, "/dev/null")
    assert "exists and is not a regular file" in str(exc.value)


@pytest.mark.parametrize(
    "dst, message",
    [
        ("/vsis3/bucket/out.tif", "is a GDAL virtual path"),
        ("gs://bucket/out.tif", "dst_href must be a local file path"),
        ("https://example.com/out.tif", "dst_href must be a local file path"),
        ("s3://bucket-only", "dst_href must be s3://<bucket>/<key>"),
    ],
)
def test_destination_forms_refused(dst: str, message: str) -> None:
    with pytest.raises(ValidationError) as exc:
        classify_destination(dst)
    assert message in str(exc.value)


def test_destination_forms_accepted(tmp_path) -> None:
    path = tmp_path / "new.tif"
    assert classify_destination(str(path)) == ("local", str(path))
    assert classify_destination(path.as_uri()) == ("local", str(path))
    assert classify_destination("s3://bucket/key.tif") == ("s3", "s3://bucket/key.tif")


def test_to_cog_writes_a_file_uri_destination(tmp_path) -> None:
    src = str(tmp_path / "in.tif")
    _write_tif(src)
    dst = tmp_path / "out.tif"
    result = to_cog(src, dst.as_uri())
    assert dst.exists() and result.size_bytes == dst.stat().st_size
