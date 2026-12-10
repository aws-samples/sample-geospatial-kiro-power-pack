"""Unit tests for :mod:`geo_raster.crs_support` (window and zone CRS handling)."""

from __future__ import annotations

import pytest

from geo_common.cog import CogMetadata
from geo_common.errors import ValidationError
from geo_raster import FeatureCollection
from geo_raster.crs_support import (
    is_projected,
    looks_lonlat_bbox,
    looks_lonlat_geojson,
    parse_crs,
    transform_bbox,
    transform_zones,
)
from geo_raster.models import GeoJSONGeometry

#: The issue's Denver box and its UTM 13N envelope (validation report, issue 3).
LONLAT_BOX = [-104.95, 39.7, -104.949, 39.701]
UTM_ENVELOPE = [504286.54, 4394462.21, 504372.34, 4394573.24]


def _meta(**overrides) -> CogMetadata:
    fields = dict(
        width=100,
        height=100,
        tile_width=100,
        tile_height=100,
        samples_per_pixel=1,
        bits_per_sample=16,
        sample_format=1,
        compression=1,
        predictor=1,
        planar_config=1,
        tile_offsets=[0],
        tile_byte_counts=[1],
        nodata=None,
        geotransform=None,
    )
    fields.update(overrides)
    return CogMetadata(**fields)


def test_transform_bbox_lonlat_to_utm13n() -> None:
    out = transform_bbox(
        LONLAT_BOX,
        parse_crs("EPSG:4326", parameter="window"),
        parse_crs("EPSG:32613", parameter="window"),
        parameter="window",
        src_label="EPSG:4326",
        dst_label="EPSG:32613",
    )
    for got, expected in zip(out, UTM_ENVELOPE):
        assert got == pytest.approx(expected, abs=0.05)


def test_transform_bbox_rejects_projected_box_declared_geographic() -> None:
    with pytest.raises(ValidationError) as exc:
        transform_bbox(
            UTM_ENVELOPE,
            parse_crs("EPSG:4326", parameter="window"),
            parse_crs("EPSG:32613", parameter="window"),
            parameter="window",
            src_label="EPSG:4326",
            dst_label="EPSG:32613",
        )
    message = str(exc.value)
    assert "not valid in EPSG:4326" in message
    assert "omit crs" in message
    assert exc.value.detail["parameter"] == "window"


def test_transform_zones_round_trips_and_keeps_input() -> None:
    ring = [
        [-104.95, 39.7],
        [-104.949, 39.7],
        [-104.949, 39.701],
        [-104.95, 39.701],
        [-104.95, 39.7],
    ]
    zones = FeatureCollection(
        features=[
            {
                "type": "Feature",
                "properties": {"zone_id": "z"},
                "geometry": {"type": "Polygon", "coordinates": [ring]},
            },
            {
                "type": "Feature",
                "properties": {"zone_id": "gc"},
                "geometry": {
                    "type": "GeometryCollection",
                    "geometries": [{"type": "Polygon", "coordinates": [ring]}],
                },
            },
        ]
    )
    wgs84 = parse_crs("EPSG:4326", parameter="crs")
    utm = parse_crs("EPSG:32613", parameter="crs")
    projected = transform_zones(
        zones, wgs84, utm, parameter="crs", src_label="EPSG:4326", dst_label="EPSG:32613"
    )
    x0, y0 = projected.features[0].geometry.coordinates[0][0]
    assert 504000 < x0 < 505000 and 4394000 < y0 < 4395000
    assert projected.features[0].properties == {"zone_id": "z"}
    back = transform_zones(
        projected, utm, wgs84, parameter="crs", src_label="EPSG:32613", dst_label="EPSG:4326"
    )
    for feature in back.features:
        geometry = feature.geometry
        if geometry.type == "GeometryCollection":
            geometry = geometry.geometries[0]
        for got, expected in zip(geometry.coordinates[0], ring):
            assert got == pytest.approx(expected, abs=1e-9)
    # The input collection is never mutated.
    assert zones.features[0].geometry.coordinates[0] == ring


def test_transform_zones_rejects_projected_zone_declared_geographic() -> None:
    zones = FeatureCollection(
        features=[
            {
                "type": "Feature",
                "properties": {},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[504000, 4394000], [504100, 4394000], [504100, 4394100], [504000, 4394000]]],
                },
            }
        ]
    )
    with pytest.raises(ValidationError) as exc:
        transform_zones(
            zones,
            parse_crs("EPSG:4326", parameter="crs"),
            parse_crs("EPSG:32613", parameter="crs"),
            parameter="crs",
            src_label="EPSG:4326",
            dst_label="EPSG:32613",
        )
    assert "omit crs" in str(exc.value)
    assert exc.value.detail["parameter"] == "crs"


def test_is_projected_branches() -> None:
    # GeoKeyDirectory model type wins when declared.
    assert is_projected(_meta(model_type=1)) is True
    assert is_projected(_meta(model_type=2, geotransform=(500000.0, 10.0, 0.0, 4.4e6, 0.0, -10.0))) is False
    # Without a model type, the extent decides.
    assert is_projected(_meta(geotransform=(500000.0, 10.0, 0.0, 4.4e6, 0.0, -10.0))) is True
    assert is_projected(_meta(geotransform=(-105.0, 0.001, 0.0, 40.0, 0.0, -0.001))) is False
    # No georeferencing at all: not known to be projected.
    assert is_projected(_meta()) is False


@pytest.mark.parametrize("value", ["not-a-crs", "", "   ", 4326, None])
def test_parse_crs_rejects_bad_values(value) -> None:
    with pytest.raises(ValidationError) as exc:
        parse_crs(value, parameter="crs")
    assert exc.value.detail["parameter"] == "crs"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("EPSG:4326", "EPSG:4326"),
        (" epsg:32613 ", "EPSG:32613"),
        ("ESRI:102003", "ESRI:102003"),
        ("OGC:CRS84", "OGC:CRS84"),
        ("ogc:CRS84", "OGC:CRS84"),  # the authority is case-insensitive, OGC codes are not
    ],
)
def test_parse_crs_accepts_authority_codes(value, expected) -> None:
    crs = parse_crs(value, parameter="crs")
    assert ":".join(crs.to_authority()) == expected


@pytest.mark.parametrize(
    "value",
    [
        "+init=/dev/stdin:x",
        "+proj=longlat +datum=WGS84 +no_defs",
        'GEOGCS["WGS 84"]',
        '{"type": "GeographicCRS"}',
        "urn:ogc:def:crs:EPSG::4326",
        "http://www.opengis.net/def/crs/EPSG/0/4326",
        "EPSG:",
        "EPSG:4326 +towgs84",
        "EPSG:4326\n+init=/dev/stdin:x",
        "IAU_2015:30100",
    ],
)
def test_parse_crs_rejects_non_authority_forms_before_pyproj(value, monkeypatch) -> None:
    """Anything but an authority code is refused before pyproj is called."""
    import pyproj

    calls = []

    def record(*args, **kwargs):
        calls.append(args)
        raise AssertionError("pyproj must not be called for a rejected crs")

    monkeypatch.setattr(pyproj.CRS, "from_user_input", record)
    monkeypatch.setattr(pyproj.CRS, "from_authority", record)
    with pytest.raises(ValidationError) as exc:
        parse_crs(value, parameter="window")
    assert "crs must be an authority code" in str(exc.value)
    assert "OGC:CRS84" in str(exc.value)
    assert exc.value.detail == {"parameter": "window"}
    assert calls == []


@pytest.mark.parametrize("value", ["EPSG:999999999", "ESRI:1", "OGC:NOPE"])
def test_parse_crs_unknown_authority_code(value) -> None:
    with pytest.raises(ValidationError) as exc:
        parse_crs(value, parameter="crs")
    assert "is not a CRS pyproj recognizes" in str(exc.value)
    assert exc.value.detail == {"parameter": "crs"}


def test_lonlat_detection() -> None:
    assert looks_lonlat_bbox(LONLAT_BOX) is True
    assert looks_lonlat_bbox(UTM_ENVELOPE) is False
    assert looks_lonlat_geojson(
        GeoJSONGeometry(type="Point", coordinates=[-104.95, 39.7])
    ) is True
    assert looks_lonlat_geojson(
        GeoJSONGeometry(type="Point", coordinates=[504286.54, 4394462.21])
    ) is False
    assert looks_lonlat_geojson(GeoJSONGeometry(type="Polygon", coordinates=[])) is False
