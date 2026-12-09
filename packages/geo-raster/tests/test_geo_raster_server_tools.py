"""Server-level tests for the window tools: schema, descriptions, budget, assets.

These check what an MCP client sees (the generated ``inputSchema`` and the tool
descriptions, which are the method docstrings) and drive the tools through the
same argument coercion the stdio runtime uses, over an ``httpx.MockTransport``
that serves in-memory COGs by byte range.
"""

from __future__ import annotations

from typing import Any, Dict

import httpx
import pytest

from _cogbuild import build_cog
from geo_common.errors import ValidationError
from geo_common.http import HttpClient
from geo_common.retry import RetryPolicy
from geo_common.runtime import build_tool_input_schema, coerce_tool_arguments
from geo_raster import GeoRasterServer
from geo_raster.window_reader import MAX_WINDOW_VALUES_ENV

_GT_UTM = (504000.0, 10.0, 0.0, 4395000.0, 0.0, -10.0)
_SIZE = 64


def _cog(value: float) -> bytes:
    return build_cog(
        width=_SIZE,
        height=_SIZE,
        tile_width=32,
        tile_height=32,
        bands=[[value] * (_SIZE * _SIZE)],
        dtype="float32",
        geotransform=_GT_UTM,
        epsg=32613,
    )


async def _no_sleep(_seconds: float) -> None:
    return None


def _server(files: Dict[str, bytes], **kwargs: Any) -> GeoRasterServer:
    """A server whose HTTP client serves ``files`` (by URL) with Range support."""

    def handler(request: httpx.Request) -> httpx.Response:
        data = files.get(str(request.url))
        if data is None:
            return httpx.Response(404)
        start, end = request.headers["Range"].removeprefix("bytes=").split("-")
        return httpx.Response(206, content=data[int(start) : int(end) + 1])

    client = HttpClient(
        RetryPolicy(max_attempts=1), transport=httpx.MockTransport(handler), sleep=_no_sleep
    )
    return GeoRasterServer(http=client, **kwargs)


async def _call(server: GeoRasterServer, name: str, arguments: Dict[str, Any]):
    """Dispatch like the stdio runtime: coerce JSON arguments, then call."""
    tool = server.get_tool(name)
    return await tool.func(**coerce_tool_arguments(tool.func, arguments))


def _window_branch(schema: Dict[str, Any], title: str) -> Dict[str, Any]:
    branches = schema["properties"]["window"]["anyOf"]
    for branch in branches:
        target = branch
        if "$ref" in branch:
            target = schema["$defs"][branch["$ref"].rsplit("/", 1)[-1]]
        if target.get("title") == title:
            return target
    raise AssertionError(f"{title} not in window anyOf: {branches}")


@pytest.mark.parametrize("tool", ["read_window", "band_math"])
def test_window_schema_is_typed(tool) -> None:
    """Criterion 3.7 / defect 3: the window schema is no longer ``{}``."""
    server = GeoRasterServer()
    schema = build_tool_input_schema(getattr(server, tool))
    assert schema["properties"]["window"] != {}
    assert "window" in schema["required"]
    pixel = _window_branch(schema, "PixelWindow")
    assert set(pixel["properties"]) == {"col_off", "row_off", "width", "height"}
    geo = _window_branch(schema, "GeoWindow")
    assert set(geo["properties"]) == {"bbox", "crs"}
    assert "file's CRS" in geo["properties"]["crs"]["description"]
    assert "no default" in geo["properties"]["crs"]["description"]


def test_band_math_and_zonal_schemas_expose_assets_and_crs() -> None:
    server = GeoRasterServer()
    band_math = build_tool_input_schema(server.band_math)
    assert band_math["properties"]["assets"] == {"type": "object"}
    assert band_math["required"] == ["expression", "window"]
    for tool in ("zonal_statistics", "zonal_band_math"):
        schema = build_tool_input_schema(getattr(server, tool))
        assert schema["properties"]["crs"] == {"type": "string"}


def test_window_tool_descriptions_state_budget_and_crs_rule() -> None:
    """Criteria 1.4 and 2.4: descriptions state the budget, the CRS rule and B<n>."""
    server = GeoRasterServer()
    read_window = server.get_tool("read_window").description
    band_math = server.get_tool("band_math").description
    for text in (read_window, band_math):
        assert "262,144" in text
        assert MAX_WINDOW_VALUES_ENV in text
        assert "file's CRS" in text
        assert "crs" in text and "no default CRS" in text
        assert "max_size" not in text
    assert "zonal_statistics" in read_window and "zonal_band_math" in read_window
    assert "``B<n>`` is band n of that file" in band_math
    assert "assets" in band_math and "B8A" in band_math
    assert "zonal_band_math" in band_math
    for tool in ("zonal_statistics", "zonal_band_math"):
        description = server.get_tool(tool).description
        assert "crs" in description and "hint" in description
        assert "no default CRS" in description


def test_catalog_entries_mention_assets_and_crs() -> None:
    entries = {e.name: e.capability_description for e in GeoRasterServer().catalog_entries()}
    assert "assets" in entries["band_math"] and "crs" in entries["band_math"]
    assert "crs" in entries["zonal_band_math"]
    assert all(len(text) <= 500 for text in entries.values())


async def test_server_band_math_assets_end_to_end() -> None:
    """NDVI through the server tool, with JSON arguments and a lon/lat window."""
    files = {
        "https://example.test/B08.tif": _cog(3.0),
        "https://example.test/B04.tif": _cog(1.0),
    }
    server = _server(files)
    try:
        result = await _call(
            server,
            "band_math",
            {
                "assets": {
                    "B08": "https://example.test/B08.tif",
                    "B04": "https://example.test/B04.tif",
                },
                "expression": "(B08 - B04) / (B08 + B04)",
                "window": {"bbox": [-104.95, 39.7, -104.949, 39.701], "crs": "EPSG:4326"},
            },
        )
    finally:
        await server.aclose()
    assert (result.width, result.height) == (10, 12)
    assert all(v == pytest.approx(0.5) for v in result.band(0))


async def test_server_rejects_lonlat_window_without_crs() -> None:
    server = _server({"https://example.test/B04.tif": _cog(1.0)})
    try:
        with pytest.raises(ValidationError) as exc:
            await _call(
                server,
                "read_window",
                {
                    "asset_href": "https://example.test/B04.tif",
                    "window": {"bbox": [-104.95, 39.7, -104.949, 39.701]},
                },
            )
    finally:
        await server.aclose()
    assert "EPSG:32613" in str(exc.value) and "transform_crs" in str(exc.value)


async def test_env_override_and_invalid_env(monkeypatch) -> None:
    """Criterion 1.5: the variable sets the server's budget; a bad value fails startup."""
    monkeypatch.setenv(MAX_WINDOW_VALUES_ENV, "abc")
    with pytest.raises(ValidationError) as exc:
        GeoRasterServer()
    assert MAX_WINDOW_VALUES_ENV in str(exc.value)
    assert exc.value.detail == {"parameter": MAX_WINDOW_VALUES_ENV}

    monkeypatch.setenv(MAX_WINDOW_VALUES_ENV, "100")
    server = _server({"https://example.test/B04.tif": _cog(1.0)})
    try:
        assert server.max_window_values == 100
        ok = await _call(
            server,
            "read_window",
            {
                "asset_href": "https://example.test/B04.tif",
                "window": {"col_off": 0, "row_off": 0, "width": 10, "height": 10},
            },
        )
        assert (ok.width, ok.height) == (10, 10)
        with pytest.raises(ValidationError) as over:
            await _call(
                server,
                "band_math",
                {
                    "asset_href": "https://example.test/B04.tif",
                    "expression": "B1 * 2",
                    "window": {"col_off": 0, "row_off": 0, "width": 11, "height": 10},
                },
            )
        assert "over the limit of 100" in str(over.value)
    finally:
        await server.aclose()

    monkeypatch.delenv(MAX_WINDOW_VALUES_ENV)
    default = GeoRasterServer()
    try:
        assert default.max_window_values == 262_144
    finally:
        await default.aclose()
    with pytest.raises(ValidationError):
        GeoRasterServer(max_window_values=0)
