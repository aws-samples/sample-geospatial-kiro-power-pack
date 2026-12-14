"""The geo-stac server refuses non-public hosts and caps response size (19-P1, 19-I2).

The default ``GeoStacServer()`` builds its client with the address guard and
the ``GEO_STAC_MAX_RESPONSE_BYTES`` cap. A real socket is only ever pointed at
127.0.0.1's closed port 9, and the guard refuses it before connecting; every
other case runs against a recording ``httpcore`` mock backend.
"""

from __future__ import annotations

import json
from typing import Any, List, Optional, Tuple

import httpcore
import pytest

from geo_common.errors import NotFoundError, ValidationError
from geo_common.http import HttpClient
from geo_common.retry import RetryPolicy
from geo_stac._netguard import (
    ALLOW_PRIVATE_HOSTS_ENV,
    AddressPolicy,
    BlockedAddressError,
    GuardedAsyncTransport,
    ResponseTooLargeError,
)
from geo_stac.server import (
    DEFAULT_MAX_RESPONSE_BYTES,
    MAX_RESPONSE_BYTES_ENV,
    GeoStacServer,
)

BBOX = (-105.1, 39.6, -104.8, 39.9)
RANGE = ("2024-04-01T00:00:00Z", "2024-09-30T23:59:59Z")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch) -> None:
    monkeypatch.delenv(ALLOW_PRIVATE_HOSTS_ENV, raising=False)
    monkeypatch.delenv(MAX_RESPONSE_BYTES_ENV, raising=False)
    for name in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.delenv(name, raising=False)


class _RecordingBackend(httpcore.AsyncMockBackend):
    def __init__(self, buffer: List[bytes]) -> None:
        super().__init__(buffer)
        self.connects: List[Tuple[str, int]] = []

    async def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        self.connects.append((host, port))
        return httpcore.AsyncMockStream(list(self._buffer))


def _http(status: str, body: bytes, *, content_length: bool = True) -> bytes:
    lines = [f"HTTP/1.1 {status}", "Content-Type: application/json", "Connection: close"]
    if content_length:
        lines.append(f"Content-Length: {len(body)}")
    return ("\r\n".join(lines) + "\r\n\r\n").encode("ascii") + body


async def _public(host: str, port: int, timeout: Optional[float]) -> List[str]:
    return {"earth-search.aws.element84.com": ["93.184.216.34"]}[host]


def _guarded_server(
    backend: _RecordingBackend, *, allow: str = "", max_response_bytes: Optional[int] = None, resolver: Any = None
) -> GeoStacServer:
    transport = GuardedAsyncTransport(
        AddressPolicy.from_env({ALLOW_PRIVATE_HOSTS_ENV: allow}, source="geo-stac"),
        source="geo-stac",
        max_response_bytes=max_response_bytes,
        limit_name=MAX_RESPONSE_BYTES_ENV,
        network_backend=backend,
        resolver=resolver,
    )
    return GeoStacServer(http=HttpClient(RetryPolicy(max_attempts=1), transport=transport))


async def test_default_server_refuses_loopback_api_url() -> None:
    server = GeoStacServer()
    try:
        with pytest.raises(BlockedAddressError) as exc:
            await server.list_collections(api_url="http://127.0.0.1:9/private/api?")
    finally:
        await server.aclose()
    assert exc.value.category.value == "validation"
    assert "geo-stac does not fetch from 127.0.0.1: it is a loopback address" in str(exc.value)
    assert ALLOW_PRIVATE_HOSTS_ENV in str(exc.value)


async def test_metadata_and_private_dns_refused_without_connecting() -> None:
    backend = _RecordingBackend([_http("200 OK", b'{"collections": []}')])

    async def resolver(host: str, port: int, timeout: Optional[float]) -> List[str]:
        return {"stac.internal": ["10.1.2.3"]}[host]

    server = _guarded_server(backend, resolver=resolver)
    with pytest.raises(BlockedAddressError) as exc:
        await server.list_collections(api_url="http://169.254.169.254/latest/meta-data/?")
    assert exc.value.detail["kind"] == "link-local"
    with pytest.raises(BlockedAddressError) as exc:
        await server.list_collections(api_url="https://stac.internal/v1")
    assert "resolves to a private address" in str(exc.value)
    await server.aclose()
    assert backend.connects == []


async def test_allowed_private_host_is_fetched_but_its_error_text_is_not_quoted() -> None:
    body = json.dumps({"message": "no route /collections; internal cluster=prod-db-7"}).encode()
    backend = _RecordingBackend([_http("404 Not Found", body)])
    server = _guarded_server(backend, allow="127.0.0.1")
    with pytest.raises(NotFoundError) as exc:
        await server.list_collections(api_url="http://127.0.0.1:8765/private/api?")
    await server.aclose()
    assert str(exc.value) == "127.0.0.1 rejected the request with HTTP 404"
    assert backend.connects == [("127.0.0.1", 8765)]


@pytest.mark.parametrize(
    ("name", "value"),
    [(MAX_RESPONSE_BYTES_ENV, "abc"), (MAX_RESPONSE_BYTES_ENV, "0"), (ALLOW_PRIVATE_HOSTS_ENV, "*")],
)
def test_malformed_setting_fails_server_startup(monkeypatch, name: str, value: str) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(ValidationError) as exc:
        GeoStacServer()
    assert name in str(exc.value)
    assert exc.value.detail == {"parameter": name}


async def test_response_cap_default_and_env(monkeypatch) -> None:
    server = GeoStacServer()
    assert server.max_response_bytes == DEFAULT_MAX_RESPONSE_BYTES == 32 * 1024 * 1024
    await server.aclose()
    monkeypatch.setenv(MAX_RESPONSE_BYTES_ENV, "4096")
    server = GeoStacServer()
    assert server.max_response_bytes == 4096
    await server.aclose()


@pytest.mark.parametrize("content_length", [True, False], ids=["declared", "streamed"])
async def test_oversized_search_page_is_an_upstream_error(content_length: bool) -> None:
    page = json.dumps({"features": [], "pad": "x" * 4096}).encode()
    assert len(page) > 4096
    backend = _RecordingBackend([_http("200 OK", page, content_length=content_length)])
    server = _guarded_server(backend, max_response_bytes=1024, resolver=_public)
    with pytest.raises(ResponseTooLargeError) as exc:
        await server.stac_search(bbox=BBOX, datetime_range=RANGE)
    await server.aclose()
    assert exc.value.category.value == "upstream"
    assert f"larger than 1,024 bytes ({MAX_RESPONSE_BYTES_ENV})" in str(exc.value)
    assert backend.connects == [("93.184.216.34", 443)]


async def test_page_under_the_cap_is_read() -> None:
    backend = _RecordingBackend([_http("200 OK", b'{"features": []}')])
    server = _guarded_server(backend, max_response_bytes=1024, resolver=_public)
    result = await server.stac_search(bbox=BBOX, datetime_range=RANGE)
    assert (result.items, result.returned, result.truncated) == ([], 0, False)
    await server.aclose()
    assert backend.connects == [("93.184.216.34", 443)]


async def test_injected_client_is_used_unchanged() -> None:
    client = HttpClient(RetryPolicy(max_attempts=1))
    server = GeoStacServer(http=client)
    assert server.http is client
    await server.aclose()
