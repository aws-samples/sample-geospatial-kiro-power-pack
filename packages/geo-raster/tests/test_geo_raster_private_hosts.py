"""The geo-raster server refuses non-public asset hosts by default (18-P2).

The default ``GeoRasterServer()`` builds its client with the address guard.
Real sockets are only ever pointed at 127.0.0.1's closed port 9; every other
case runs against a recording ``httpcore`` mock backend.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import httpcore
import pytest

from _cogbuild import build_cog
from geo_common.errors import ValidationError
from geo_common.http import HttpClient
from geo_common.retry import RetryPolicy
from geo_common.runtime import coerce_tool_arguments
from geo_raster import GeoRasterServer
from geo_raster._netguard import (
    ALLOW_PRIVATE_HOSTS_ENV,
    AddressPolicy,
    BlockedAddressError,
    GuardedAsyncTransport,
)

_CLOSED = "http://127.0.0.1:9/x.tif"
_GT_UTM = (504000.0, 10.0, 0.0, 4395000.0, 0.0, -10.0)
_RING = [[504000, 4394900], [504100, 4394900], [504100, 4395000], [504000, 4395000], [504000, 4394900]]
_ZONES = {
    "type": "FeatureCollection",
    "features": [
        {
            "type": "Feature",
            "properties": {"zone_id": "z"},
            "geometry": {"type": "Polygon", "coordinates": [_RING]},
        }
    ],
}


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch) -> None:
    monkeypatch.delenv(ALLOW_PRIVATE_HOSTS_ENV, raising=False)
    for name in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.delenv(name, raising=False)


class _RecordingBackend(httpcore.AsyncMockBackend):
    def __init__(self, buffer: List[bytes]) -> None:
        super().__init__(buffer)
        self.connects: List[Tuple[str, int]] = []

    async def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        self.connects.append((host, port))
        return httpcore.AsyncMockStream(list(self._buffer))


def _ok(body: bytes) -> bytes:
    head = f"HTTP/1.1 200 OK\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n"
    return head.encode("ascii") + body


def _cog() -> bytes:
    return build_cog(
        width=8,
        height=8,
        tile_width=8,
        tile_height=8,
        bands=[[float(i) for i in range(64)]],
        dtype="float32",
        geotransform=_GT_UTM,
        epsg=32613,
    )


async def _call(server: GeoRasterServer, name: str, arguments: Dict[str, Any]):
    """Dispatch like the stdio runtime: coerce JSON arguments, then call."""
    tool = server.get_tool(name)
    return await tool.func(**coerce_tool_arguments(tool.func, arguments))


def _guarded_server(
    backend: _RecordingBackend,
    *,
    allow: str = "",
    resolver: Optional[Any] = None,
) -> GeoRasterServer:
    transport = GuardedAsyncTransport(
        AddressPolicy.from_env({ALLOW_PRIVATE_HOSTS_ENV: allow}, source="geo-raster"),
        source="geo-raster",
        network_backend=backend,
        resolver=resolver,
    )
    return GeoRasterServer(http=HttpClient(RetryPolicy(max_attempts=1), transport=transport))


_TOOL_CALLS = [
    ("read_window", {"asset_href": _CLOSED, "window": {"col_off": 0, "row_off": 0, "width": 1, "height": 1}}),
    (
        "band_math",
        {
            "expression": "(B08 - B04) / (B08 + B04)",
            "window": {"col_off": 0, "row_off": 0, "width": 1, "height": 1},
            "assets": {"B08": _CLOSED, "B04": _CLOSED},
        },
    ),
    ("zonal_statistics", {"raster_href": _CLOSED, "zones": _ZONES}),
    (
        "zonal_band_math",
        {"assets": {"B08": _CLOSED, "B04": _CLOSED}, "expression": "B08 - B04", "zones": _ZONES},
    ),
]


@pytest.mark.parametrize(("tool", "arguments"), _TOOL_CALLS, ids=[t for t, _ in _TOOL_CALLS])
async def test_default_server_refuses_loopback_href(tool: str, arguments: Dict[str, Any]) -> None:
    server = GeoRasterServer()
    try:
        with pytest.raises(BlockedAddressError) as exc:
            await _call(server, tool, arguments)
    finally:
        await server.aclose()
    assert exc.value.category.value == "validation"
    assert "geo-raster does not fetch from 127.0.0.1: it is a loopback address" in str(exc.value)
    assert ALLOW_PRIVATE_HOSTS_ENV in str(exc.value)


def test_malformed_allow_list_fails_server_startup(monkeypatch) -> None:
    monkeypatch.setenv(ALLOW_PRIVATE_HOSTS_ENV, "*")
    with pytest.raises(ValidationError) as exc:
        GeoRasterServer()
    assert ALLOW_PRIVATE_HOSTS_ENV in str(exc.value)
    assert exc.value.detail == {"parameter": ALLOW_PRIVATE_HOSTS_ENV}


async def test_metadata_and_private_dns_refused_without_connecting() -> None:
    backend = _RecordingBackend([_ok(_cog())])

    async def resolver(host: str, port: int, timeout: Optional[float]) -> List[str]:
        return {"rasters.internal": ["10.1.2.3"]}[host]

    server = _guarded_server(backend, resolver=resolver)
    window = {"col_off": 0, "row_off": 0, "width": 1, "height": 1}
    with pytest.raises(BlockedAddressError) as exc:
        await _call(
            server,
            "read_window",
            {"asset_href": "http://169.254.169.254/latest/meta-data/x.tif", "window": window},
        )
    assert exc.value.detail["kind"] == "link-local"
    with pytest.raises(BlockedAddressError) as exc:
        await _call(server, "zonal_statistics", {"raster_href": "https://rasters.internal/b.tif", "zones": _ZONES})
    assert "resolves to a private address" in str(exc.value)
    await server.aclose()
    assert backend.connects == []


async def test_allowed_private_host_reads_through_the_guard() -> None:
    backend = _RecordingBackend([_ok(_cog())])
    server = _guarded_server(backend, allow="127.0.0.1")
    result = await _call(
        server,
        "read_window",
        {
            "asset_href": "http://127.0.0.1:8765/x.tif",
            "window": {"col_off": 2, "row_off": 1, "width": 2, "height": 2},
        },
    )
    stats = await _call(server, "zonal_statistics", {"raster_href": "http://127.0.0.1:8765/x.tif", "zones": _ZONES})
    await server.aclose()
    assert result.data == [[10.0, 11.0, 18.0, 19.0]]
    # The 8 x 8 raster lies inside the 10 x 10 zone: every cell counts.
    assert (stats[0].statistics["count"], stats[0].statistics["mean"]) == (64, 31.5)
    assert backend.connects and set(backend.connects) == {("127.0.0.1", 8765)}


async def test_injected_client_is_used_unchanged() -> None:
    client = HttpClient(RetryPolicy(max_attempts=1))
    server = GeoRasterServer(http=client)
    assert server.http is client
    await server.aclose()
