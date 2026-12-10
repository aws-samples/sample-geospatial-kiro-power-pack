"""``transform_crs`` accepts only CRS authority codes (security review 0-P2).

PROJ strings such as ``+init=/dev/stdin:x`` make PROJ open files and URLs, so
every non-authority form must be refused before pyproj is called.
"""

from __future__ import annotations

import json

import pyproj
import pytest

from geo_common.errors import ErrorCategory, ValidationError

from geo_ops.models import GeoJSONGeometry
from geo_ops.server import GeoOpsServer
from geo_ops.transform import transform_crs

_POINT = GeoJSONGeometry(type="Point", coordinates=[10.0, 50.0])

_WKT = pyproj.CRS.from_epsg(4326).to_wkt()
_PROJJSON = json.dumps(pyproj.CRS.from_epsg(4326).to_json_dict())

_REJECTED = [
    "+init=/dev/stdin:x",
    "+proj=longlat +datum=WGS84 +no_defs",
    "init=epsg:4326",
    _WKT,
    _PROJJSON,
    "urn:ogc:def:crs:EPSG::4326",
    "http://www.opengis.net/def/crs/EPSG/0/4326",
    "EPSG:4326+5773",
    "EPSG:-1",
    "EPSG:",
    "4326",
    "WGS84",
    "",
    "   ",
]


@pytest.mark.parametrize(
    "src, dst",
    [
        ("EPSG:4326", "EPSG:3857"),
        ("epsg:4326", "EPSG:3857"),
        ("  EPSG:4326 ", "Epsg:3857"),
        ("EPSG:4326", "ESRI:102003"),
        ("OGC:CRS84", "EPSG:3857"),
    ],
)
def test_authority_codes_are_accepted(src: str, dst: str) -> None:
    out = transform_crs(_POINT, src_crs=src, dst_crs=dst)
    assert out.type == "Point"
    assert len(out.coordinates) == 2


def test_ogc_crs84_is_lon_lat() -> None:
    out = transform_crs(_POINT, src_crs="OGC:CRS84", dst_crs="EPSG:4326")
    assert out.coordinates == pytest.approx([10.0, 50.0])


@pytest.fixture
def no_pyproj(monkeypatch) -> None:
    def _boom(*args, **kwargs):
        raise AssertionError("pyproj was called")

    monkeypatch.setattr(pyproj.Transformer, "from_crs", _boom)
    monkeypatch.setattr(pyproj.CRS, "from_authority", _boom)
    monkeypatch.setattr(pyproj.CRS, "from_user_input", _boom)


@pytest.mark.parametrize("bad", _REJECTED)
@pytest.mark.parametrize("side", ["src_crs", "dst_crs"])
def test_non_authority_forms_are_rejected_before_pyproj(
    no_pyproj, bad: str, side: str
) -> None:
    kwargs = {"src_crs": "EPSG:4326", "dst_crs": "EPSG:3857"}
    kwargs[side] = bad
    with pytest.raises(ValidationError) as exc:
        transform_crs(_POINT, **kwargs)
    assert exc.value.category is ErrorCategory.VALIDATION
    assert exc.value.detail == kwargs
    assert exc.value.message.startswith(f"{side} must be an authority code")
    assert "EPSG:<number>, ESRI:<number>" in exc.value.message


def test_unknown_code_is_validation_error() -> None:
    with pytest.raises(ValidationError) as exc:
        transform_crs(_POINT, src_crs="EPSG:4326", dst_crs="EPSG:999999")
    assert exc.value.detail == {"src_crs": "EPSG:4326", "dst_crs": "EPSG:999999"}


async def test_server_tool_rejects_proj_init_string(no_pyproj) -> None:
    with pytest.raises(ValidationError) as exc:
        await GeoOpsServer().transform_crs(
            geometry=_POINT, src_crs="+init=/dev/stdin:x", dst_crs="EPSG:3857"
        )
    assert "src_crs must be an authority code" in exc.value.message
