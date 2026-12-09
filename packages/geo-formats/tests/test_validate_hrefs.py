"""Which hrefs ``validate_format`` reads, and how (security review 0-P1).

Offline: S3 calls are monkeypatched, HTTP goes through ``httpx.MockTransport``
or the address guard over a recording ``httpcore`` mock backend. The one
exception is the GDAL content test (review R-1): it runs a recording HTTP
server on 127.0.0.1 so it can prove GDAL sends no request of its own.
"""

from __future__ import annotations

import http.server
import os
import threading
from typing import Any, Dict, List, Optional, Tuple

import httpcore
import httpx
import pyarrow as pa
import pyarrow.fs as pafs
import pyarrow.parquet as pq
import pytest
import rasterio
import rasterio.env
from rasterio.errors import RasterioIOError

from geo_common.errors import ValidationError

from geo_formats._netguard import (
    ALLOW_PRIVATE_HOSTS_ENV,
    AddressPolicy,
    BlockedAddressError,
    GuardedSyncTransport,
    ResponseTooLargeError,
)
from geo_formats.hrefs import (
    DEFAULT_MAX_DOWNLOAD_BYTES,
    MAX_DOWNLOAD_BYTES_ENV,
    USE_AWS_CREDENTIALS_ENV,
    HrefPolicy,
    classify_href,
)
from geo_formats.server import GeoFormatsServer
from geo_formats.validate import validate_format

_ENV_VARS = (
    ALLOW_PRIVATE_HOSTS_ENV,
    MAX_DOWNLOAD_BYTES_ENV,
    USE_AWS_CREDENTIALS_ENV,
    "http_proxy",
    "HTTP_PROXY",
    "https_proxy",
    "HTTPS_PROXY",
    "all_proxy",
    "ALL_PROXY",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch) -> None:
    for name in _ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def _write_geoparquet(path: str) -> None:
    table = pa.table({"id": [1, 2]}).replace_schema_metadata(
        {b"geo": b'{"version": "1.0.0", "primary_column": "geometry"}'}
    )
    pq.write_table(table, path)


def _geoparquet_bytes(tmp_path) -> bytes:
    path = str(tmp_path / "source.parquet")
    _write_geoparquet(path)
    with open(path, "rb") as fh:
        return fh.read()


@pytest.fixture
def no_readers(monkeypatch) -> None:
    """Fail the test if rasterio or pyarrow is asked to open anything."""

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"reader called with {args!r} {kwargs!r}")

    monkeypatch.setattr(rasterio, "open", _boom)
    monkeypatch.setattr(pq, "read_schema", _boom)
    monkeypatch.setattr(pafs, "S3FileSystem", _boom)
    monkeypatch.setattr(pafs, "resolve_s3_region", _boom)


def _within(seconds: float, fn, *args: Any, **kwargs: Any) -> Any:
    """Run ``fn`` in a daemon thread; fail if it does not return in time."""
    box: Dict[str, Any] = {}

    def _run() -> None:
        try:
            box["value"] = fn(*args, **kwargs)
        except BaseException as exc:  # pragma: no cover - surfaced below
            box["error"] = exc

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    thread.join(seconds)
    assert not thread.is_alive(), f"{fn.__name__} blocked for more than {seconds} s"
    if "error" in box:
        raise box["error"]
    return box["value"]


# ---------------------------------------------------------------------------
# Policy and classification
# ---------------------------------------------------------------------------


def test_policy_defaults() -> None:
    policy = HrefPolicy.from_env({})
    assert policy.use_aws_credentials is False
    assert policy.max_download_bytes == DEFAULT_MAX_DOWNLOAD_BYTES == 536_870_912
    assert policy.address_policy == AddressPolicy()


@pytest.mark.parametrize("raw", ["1", "true", "TRUE", " yes ", "On"])
def test_policy_credentials_opt_in(raw: str) -> None:
    assert HrefPolicy.from_env({USE_AWS_CREDENTIALS_ENV: raw}).use_aws_credentials


@pytest.mark.parametrize("raw", ["", " ", "0", "false", "No", "OFF"])
def test_policy_credentials_off(raw: str) -> None:
    assert not HrefPolicy.from_env({USE_AWS_CREDENTIALS_ENV: raw}).use_aws_credentials


@pytest.mark.parametrize(
    "name, raw",
    [
        (USE_AWS_CREDENTIALS_ENV, "maybe"),
        (MAX_DOWNLOAD_BYTES_ENV, "0"),
        (MAX_DOWNLOAD_BYTES_ENV, "1MB"),
        (ALLOW_PRIVATE_HOSTS_ENV, "not a host!"),
    ],
)
def test_bad_env_value_fails_server_startup(monkeypatch, name: str, raw: str) -> None:
    monkeypatch.setenv(name, raw)
    with pytest.raises(ValidationError) as exc:
        GeoFormatsServer()
    assert name in exc.value.message


def test_server_reads_policy_from_env(monkeypatch) -> None:
    monkeypatch.setenv(USE_AWS_CREDENTIALS_ENV, "true")
    monkeypatch.setenv(MAX_DOWNLOAD_BYTES_ENV, "1024")
    monkeypatch.setenv(ALLOW_PRIVATE_HOSTS_ENV, "10.0.0.0/8")
    policy = GeoFormatsServer().href_policy
    assert policy.use_aws_credentials is True
    assert policy.max_download_bytes == 1024
    assert len(policy.address_policy.networks) == 1


@pytest.mark.parametrize(
    "href, expected",
    [
        ("/data/x.parquet", ("local", "/data/x.parquet")),
        ("relative/x.tif", ("local", "relative/x.tif")),
        ("C:\\data\\x.tif", ("local", "C:\\data\\x.tif")),
        ("file:///data/x%20y.parquet", ("local", "/data/x y.parquet")),
        ("file://localhost/data/x.parquet", ("local", "/data/x.parquet")),
        ("s3://bucket/key.parquet", ("s3", "s3://bucket/key.parquet")),
        ("https://example.com/x.tif", ("http", "https://example.com/x.tif")),
        ("HTTP://example.com/x.tif", ("http", "HTTP://example.com/x.tif")),
    ],
)
def test_classify_href(href: str, expected: Tuple[str, str]) -> None:
    assert classify_href(href) == expected


# ---------------------------------------------------------------------------
# Local files
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("as_uri", [False, True])
def test_local_geoparquet_validates(tmp_path, as_uri: bool) -> None:
    path = tmp_path / "ok.parquet"
    _write_geoparquet(str(path))
    href = path.as_uri() if as_uri else str(path)
    result = validate_format(href, "GeoParquet")
    assert result.valid is True
    assert result.detail["has_geo_metadata"] is True


@pytest.mark.parametrize("fmt", ["COG", "GeoParquet"])
@pytest.mark.parametrize("kind", ["directory", "devnull", "fifo"])
def test_non_regular_local_files_are_not_opened(
    tmp_path, no_readers, kind: str, fmt: str
) -> None:
    if kind == "directory":
        href = str(tmp_path)
    elif kind == "devnull":
        href = os.devnull
    else:
        if not hasattr(os, "mkfifo"):
            pytest.skip("os.mkfifo is not available")
        href = str(tmp_path / "pipe")
        os.mkfifo(href)
    result = _within(5.0, validate_format, href, fmt)
    assert result.valid is False
    assert result.reason == (
        f"could not open {href}: not a regular file; directories, devices, "
        "FIFOs and sockets are not read"
    )
    assert result.detail == {"href": href}


@pytest.mark.parametrize(
    "href_factory",
    [
        lambda tmp: str(tmp / "missing.tif"),
        lambda tmp: "/vsicurl/http://127.0.0.1:9/x.tif",
        lambda tmp: "file://localhost/vsimem/x.tif",
    ],
)
def test_missing_and_gdal_virtual_paths_are_not_opened(
    tmp_path, no_readers, href_factory
) -> None:
    href = href_factory(tmp_path)
    result = validate_format(href, "COG")
    assert result.valid is False
    assert result.reason.endswith(": no such file")


# ---------------------------------------------------------------------------
# Refused schemes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "href",
    [
        "gs://b/k.parquet",
        "az://c/k",
        "hdfs://namenode/k.parquet",
        "zip+https://h/x.zip",
        "ftp://h/x.tif",
        "file://otherhost/x.tif",
    ],
)
def test_other_schemes_are_refused(no_readers, href: str) -> None:
    with pytest.raises(ValidationError) as exc:
        validate_format(href, "GeoParquet")
    assert exc.value.message == (
        "href must be a local file path, a file:// URI, an s3:// URI or an "
        "http(s):// URL"
    )
    assert exc.value.detail == {"parameter": "href"}


@pytest.mark.parametrize("href", ["s3://bucket-only", "s3://bucket-only/", "s3:///key"])
def test_s3_without_bucket_or_key_is_invalid(no_readers, href: str) -> None:
    result = validate_format(href, "GeoParquet")
    assert result.valid is False
    assert result.reason == "s3 href must be s3://<bucket>/<key>"


# ---------------------------------------------------------------------------
# S3: anonymous unless the operator opts in
# ---------------------------------------------------------------------------


class _S3Recorder:
    def __init__(self, monkeypatch) -> None:
        self.filesystems: List[Dict[str, Any]] = []
        self.regions: List[str] = []
        self.reads: List[Tuple[Tuple[Any, ...], Dict[str, Any]]] = []
        schema = pa.schema([("id", pa.int64())]).with_metadata({b"geo": b"{}"})

        def _fs(**kwargs: Any) -> str:
            self.filesystems.append(kwargs)
            return "fake-fs"

        def _region(bucket: str) -> str:
            self.regions.append(bucket)
            return "eu-test-1"

        def _read(*args: Any, **kwargs: Any) -> pa.Schema:
            self.reads.append((args, kwargs))
            return schema

        monkeypatch.setattr(pafs, "S3FileSystem", _fs)
        monkeypatch.setattr(pafs, "resolve_s3_region", _region)
        monkeypatch.setattr(pq, "read_schema", _read)


def test_s3_geoparquet_is_read_anonymously(monkeypatch) -> None:
    rec = _S3Recorder(monkeypatch)
    result = validate_format("s3://bucket/dir/k.parquet", "GeoParquet", policy=HrefPolicy())
    assert result.valid is True
    assert rec.regions == ["bucket"]
    assert rec.filesystems == [{"anonymous": True, "region": "eu-test-1"}]
    assert rec.reads == [(("bucket/dir/k.parquet",), {"filesystem": "fake-fs"})]


def test_s3_geoparquet_uses_credentials_only_with_opt_in(monkeypatch) -> None:
    rec = _S3Recorder(monkeypatch)
    monkeypatch.setenv(USE_AWS_CREDENTIALS_ENV, "true")
    href = "s3://bucket/dir/k.parquet"
    result = validate_format(href, "GeoParquet")
    assert result.valid is True
    assert rec.filesystems == [] and rec.regions == []
    assert rec.reads == [((href,), {})]


def test_s3_geoparquet_region_failure_is_invalid(monkeypatch) -> None:
    _S3Recorder(monkeypatch)

    def _no_region(bucket: str) -> str:
        raise OSError("bucket not found")

    monkeypatch.setattr(pafs, "resolve_s3_region", _no_region)
    result = validate_format("s3://nope/k.parquet", "GeoParquet", policy=HrefPolicy())
    assert result.valid is False
    assert result.reason == "could not open as Parquet: bucket not found"


def _record_rasterio_open(monkeypatch) -> List[Optional[str]]:
    seen: List[Optional[str]] = []

    def _open(path: Any, *args: Any, **kwargs: Any) -> Any:
        seen.append(
            rasterio.env.getenv().get("AWS_NO_SIGN_REQUEST")
            if rasterio.env.hasenv()
            else None
        )
        raise RasterioIOError("stop here")

    monkeypatch.setattr(rasterio, "open", _open)
    return seen


def test_s3_cog_is_opened_unsigned(monkeypatch) -> None:
    seen = _record_rasterio_open(monkeypatch)
    result = validate_format("s3://bucket/x.tif", "COG", policy=HrefPolicy())
    assert seen == ["YES"]
    assert result.valid is False
    assert result.reason == "could not open as a GeoTIFF: stop here"


def test_s3_cog_signed_only_with_opt_in(monkeypatch) -> None:
    seen = _record_rasterio_open(monkeypatch)
    validate_format(
        "s3://bucket/x.tif", "COG", policy=HrefPolicy(use_aws_credentials=True)
    )
    assert seen == [None]


# ---------------------------------------------------------------------------
# HTTP(S): guarded, capped download to a temporary copy
# ---------------------------------------------------------------------------


@pytest.fixture
def temp_dir(tmp_path, monkeypatch):
    import tempfile

    target = tmp_path / "downloads"
    target.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(target))
    return target


def _leftovers(directory) -> List[str]:
    return [p.name for p in directory.iterdir() if p.name.startswith("geo-formats-validate-")]


def test_http_geoparquet_validates_from_temporary_copy(tmp_path, temp_dir) -> None:
    body = _geoparquet_bytes(tmp_path)
    seen_paths: List[str] = []
    real_read = pq.read_schema

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body)

    def _read(path: Any, **kwargs: Any) -> Any:
        seen_paths.append(path)
        return real_read(path, **kwargs)

    url = "https://data.example.com/out/x.parquet"
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(pq, "read_schema", _read)
        result = validate_format(
            url, "GeoParquet", policy=HrefPolicy(), transport=httpx.MockTransport(handler)
        )
    assert result.valid is True
    assert result.detail == {"columns": ["id"], "has_geo_metadata": True}
    assert len(seen_paths) == 1
    assert os.path.dirname(seen_paths[0]) == str(temp_dir)
    assert os.path.basename(seen_paths[0]).endswith(".parquet")
    assert _leftovers(temp_dir) == []


def test_http_invalid_body_reports_url_not_temp_path(temp_dir) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"not a parquet file")

    url = "https://data.example.com/x.parquet"
    result = validate_format(
        url, "GeoParquet", policy=HrefPolicy(), transport=httpx.MockTransport(handler)
    )
    assert result.valid is False
    assert result.reason.startswith("could not open as Parquet")
    assert result.detail == {"href": url}
    assert "geo-formats-validate-" not in result.reason
    assert str(temp_dir) not in result.reason
    assert _leftovers(temp_dir) == []


def test_http_body_over_cap_raises(temp_dir) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"x" * 2048)

    with pytest.raises(ResponseTooLargeError) as exc:
        validate_format(
            "https://data.example.com/big.parquet",
            "GeoParquet",
            policy=HrefPolicy(max_download_bytes=1024),
            transport=httpx.MockTransport(handler),
        )
    assert MAX_DOWNLOAD_BYTES_ENV in exc.value.message
    assert _leftovers(temp_dir) == []


def test_http_404_is_invalid(temp_dir) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, content=b"no")

    result = validate_format(
        "https://data.example.com/missing.tif",
        "COG",
        policy=HrefPolicy(),
        transport=httpx.MockTransport(handler),
    )
    assert result.valid is False
    assert result.reason == "could not download data.example.com: HTTP 404"
    assert _leftovers(temp_dir) == []


def test_default_policy_refuses_loopback(no_readers) -> None:
    with pytest.raises(BlockedAddressError) as exc:
        validate_format("http://127.0.0.1:9/x.parquet", "GeoParquet")
    assert exc.value.detail["kind"] == "loopback"
    assert ALLOW_PRIVATE_HOSTS_ENV in exc.value.message


async def test_server_refuses_loopback(no_readers) -> None:
    with pytest.raises(BlockedAddressError) as exc:
        await GeoFormatsServer().validate_format(
            href="http://localhost:9/x.tif", fmt="COG"
        )
    assert exc.value.detail["kind"] == "loopback"


class _SyncBackend(httpcore.MockBackend):
    """Serves one canned response per connection, in order; records connects."""

    def __init__(self, responses: List[bytes]) -> None:
        super().__init__([])
        self._responses = list(responses)
        self.connects: List[Tuple[str, int]] = []

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        self.connects.append((host, port))
        return httpcore.MockStream([self._responses.pop(0)])


def _raw(status: str, body: bytes = b"", headers: Optional[Dict[str, str]] = None) -> bytes:
    lines = [f"HTTP/1.1 {status}", "Connection: close", f"Content-Length: {len(body)}"]
    lines += [f"{k}: {v}" for k, v in (headers or {}).items()]
    return ("\r\n".join(lines) + "\r\n\r\n").encode("ascii") + body


def test_guarded_download_of_public_host(tmp_path, temp_dir) -> None:
    backend = _SyncBackend([_raw("200 OK", _geoparquet_bytes(tmp_path))])
    transport = GuardedSyncTransport(
        AddressPolicy(),
        source="geo-formats",
        network_backend=backend,
        resolver=lambda host, port, timeout: ["93.184.216.34"],
    )
    result = validate_format(
        "http://data.example.com/x.parquet",
        "GeoParquet",
        policy=HrefPolicy(),
        transport=transport,
    )
    assert result.valid is True
    assert backend.connects == [("93.184.216.34", 80)]


@pytest.mark.parametrize(
    "url", ["http://169.254.169.254/latest/meta-data/", "http://[fd00:ec2::254]/"]
)
def test_metadata_address_is_refused_without_connecting(temp_dir, url: str) -> None:
    backend = _SyncBackend([])
    transport = GuardedSyncTransport(
        AddressPolicy(), source="geo-formats", network_backend=backend
    )
    with pytest.raises(BlockedAddressError):
        validate_format(url, "COG", policy=HrefPolicy(), transport=transport)
    assert backend.connects == []
    assert _leftovers(temp_dir) == []


def test_redirect_to_private_host_is_refused(temp_dir) -> None:
    backend = _SyncBackend(
        [_raw("302 Found", headers={"Location": "http://10.0.0.5/x.parquet"})]
    )
    transport = GuardedSyncTransport(
        AddressPolicy(),
        source="geo-formats",
        network_backend=backend,
        resolver=lambda host, port, timeout: ["93.184.216.34"],
    )
    with pytest.raises(BlockedAddressError) as exc:
        validate_format(
            "http://data.example.com/x.parquet",
            "GeoParquet",
            policy=HrefPolicy(),
            transport=transport,
        )
    assert exc.value.detail["kind"] == "private"
    assert backend.connects == [("93.184.216.34", 80)]
    assert _leftovers(temp_dir) == []


# ---------------------------------------------------------------------------
# GDAL must not follow URLs written inside the file (review R-1)
# ---------------------------------------------------------------------------


class _RecordingHandler(http.server.BaseHTTPRequestHandler):
    requests: List[Tuple[str, str]] = []

    def _record(self) -> None:
        type(self).requests.append((self.command, self.path))
        self.send_response(404)
        self.send_header("Content-Length", "0")
        self.end_headers()

    do_GET = do_HEAD = do_POST = _record

    def log_message(self, *args: Any) -> None:  # keep test output quiet
        pass


@pytest.fixture
def recording_server():
    """A 127.0.0.1 HTTP server that records every request GDAL might send."""
    _RecordingHandler.requests = []
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RecordingHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield "http://127.0.0.1:%d" % server.server_address[1], _RecordingHandler.requests
    finally:
        server.shutdown()
        server.server_close()


def _wmts_document(base: str) -> bytes:
    return (
        "<GDAL_WMTS><GetCapabilitiesUrl>%s/latest/meta-data/caps"
        "</GetCapabilitiesUrl></GDAL_WMTS>" % base
    ).encode("ascii")


def _vrt_document(base: str) -> bytes:
    return (
        '<VRTDataset rasterXSize="1" rasterYSize="1">'
        '<VRTRasterBand dataType="Byte" band="1"><SimpleSource>'
        '<SourceFilename relativeToVRT="0">/vsicurl/%s/vrt-src.tif</SourceFilename>'
        "<SourceBand>1</SourceBand></SimpleSource></VRTRasterBand></VRTDataset>"
        % base
    ).encode("ascii")


_URL_DOCUMENTS = [
    pytest.param(_wmts_document, id="gdal-wmts"),
    pytest.param(_vrt_document, id="vrt-vsicurl"),
]


@pytest.mark.parametrize("document", _URL_DOCUMENTS)
def test_local_file_naming_urls_is_not_followed(
    tmp_path, recording_server, document
) -> None:
    base, requests = recording_server
    path = tmp_path / "looks-like.tif"
    path.write_bytes(document(base))
    result = validate_format(str(path), "COG")
    assert result.valid is False
    assert result.reason.startswith("could not open as a GeoTIFF")
    assert requests == []


@pytest.mark.parametrize("document", _URL_DOCUMENTS)
def test_downloaded_file_naming_urls_is_not_followed(
    temp_dir, recording_server, document
) -> None:
    base, requests = recording_server
    body = document(base)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body)

    result = validate_format(
        "https://data.example.com/x.tif",
        "COG",
        policy=HrefPolicy(),
        transport=httpx.MockTransport(handler),
    )
    assert result.valid is False
    assert result.reason.startswith("could not open as a GeoTIFF")
    assert requests == []
    assert _leftovers(temp_dir) == []


def test_cog_is_opened_with_the_gtiff_driver_only(monkeypatch) -> None:
    seen: List[Any] = []

    def _open(path: Any, *args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs.get("driver"))
        raise RasterioIOError("stop here")

    monkeypatch.setattr(rasterio, "open", _open)
    validate_format("s3://bucket/x.tif", "COG", policy=HrefPolicy())
    validate_format(
        "s3://bucket/x.tif", "COG", policy=HrefPolicy(use_aws_credentials=True)
    )
    assert seen == ["GTiff", "GTiff"]
