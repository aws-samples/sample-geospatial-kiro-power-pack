"""CRS handling for geo-raster's window boxes and vector zones.

Window boxes (``GeoWindow.bbox``) and zonal ``zones`` are interpreted in the
raster file's own CRS unless the caller names theirs with ``crs``; then they are
transformed to the file's CRS here. There is deliberately **no default CRS**:
omitting ``crs`` keeps the long-standing meaning "coordinates are in the file's
CRS", so existing calls that pass UTM boxes keep working unchanged.

The file's CRS comes from the GeoKeyDirectory that :mod:`geo_common.cog` parses
into :attr:`~geo_common.cog.CogMetadata.epsg`. The helpers also detect the
common mistake of passing longitude/latitude to a projected file without
``crs``, so the tools can say so instead of failing with a bare "does not
overlap" or returning an unexplained ``no_data``.

pyproj is imported lazily inside the functions that need it, so importing the
server stays cheap.
"""

from __future__ import annotations

import math
import re
from typing import Any, Callable, Iterator, List, Sequence, Tuple

from geo_common.cog import CogMetadata
from geo_common.errors import ValidationError
from geo_common.raster_models import Feature, FeatureCollection, GeoJSONGeometry

__all__ = [
    "parse_crs",
    "file_crs",
    "file_crs_label",
    "is_projected",
    "looks_lonlat_bbox",
    "looks_lonlat_geojson",
    "transform_bbox",
    "bbox_to_file_crs",
    "zones_to_file_crs",
    "transform_zones",
    "lonlat_window_message",
    "lonlat_zone_hint",
]

_SOURCE = "geo-raster"

#: ``EPSG:<n>`` / ``ESRI:<n>`` (case-insensitive authority, ASCII digits).
_NUMERIC_AUTHORITY_RE = re.compile(r"(?i:(EPSG|ESRI)):([0-9]{1,9})", re.ASCII)
#: ``OGC:<code>``, e.g. ``OGC:CRS84``.
_OGC_AUTHORITY_RE = re.compile(r"(?i:OGC):([A-Za-z0-9]{1,16})", re.ASCII)

BBox = Tuple[float, float, float, float]


def parse_crs(value: object, *, parameter: str) -> Any:
    """Parse a CRS authority code (e.g. ``"EPSG:4326"``) into a ``pyproj.CRS``.

    Only authority codes are accepted: ``EPSG:<number>``, ``ESRI:<number>``
    and OGC codes such as ``OGC:CRS84`` (case-insensitive). PROJ strings, WKT,
    PROJJSON, URNs and CRS URLs are rejected before pyproj sees them, because
    PROJ would open the files and URLs they name (``+init=/dev/stdin`` hangs
    the server). The CRS is built with ``CRS.from_authority``, a local
    ``proj.db`` lookup. A blank or non-string value, another form, or a code
    pyproj does not know raises a :class:`ValidationError` naming
    ``parameter``.
    """
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(
            "crs must be a non-empty CRS identifier such as 'EPSG:4326'",
            source=_SOURCE,
            detail={"parameter": parameter},
        )
    text = value.strip()
    match = _NUMERIC_AUTHORITY_RE.fullmatch(text)
    if match is not None:
        authority, code = match.group(1).upper(), match.group(2)
    else:
        match = _OGC_AUTHORITY_RE.fullmatch(text)
        if match is None:
            raise ValidationError(
                "crs must be an authority code: EPSG:<number>, ESRI:<number> or an "
                "OGC code such as OGC:CRS84 (for example 'EPSG:4326'); PROJ "
                "strings, WKT and PROJJSON are not accepted",
                source=_SOURCE,
                detail={"parameter": parameter},
            )
        authority, code = "OGC", match.group(1)
    from pyproj import CRS
    from pyproj.exceptions import CRSError

    try:
        return CRS.from_authority(authority, code)
    except (CRSError, RecursionError, ValueError) as exc:
        raise ValidationError(
            f"crs {value!r} is not a CRS pyproj recognizes; use an "
            "identifier such as 'EPSG:4326'",
            source=_SOURCE,
            detail={"parameter": parameter},
        ) from exc


def file_crs(meta: CogMetadata, *, parameter: str) -> Any:
    """Return the file's declared CRS as a ``pyproj.CRS``.

    Raises :class:`ValidationError` when the file declares no EPSG code, since
    coordinates in another CRS cannot then be transformed to it.
    """
    if meta.epsg is None:
        raise ValidationError(
            "crs was given, but this file declares no EPSG code, so the "
            "coordinates can't be transformed to it. Pass them in the file's own "
            "coordinates and omit crs.",
            source=_SOURCE,
            detail={"parameter": parameter},
        )
    from pyproj import CRS
    from pyproj.exceptions import CRSError

    try:
        return CRS.from_epsg(meta.epsg)
    except CRSError as exc:
        raise ValidationError(
            f"this file declares {meta.crs}, which pyproj does not recognize, so "
            "coordinates can't be transformed to it. Pass them in the file's own "
            "CRS and omit crs.",
            source=_SOURCE,
            detail={"parameter": parameter, "asset_crs": meta.crs},
        ) from exc


def file_crs_label(meta: CogMetadata) -> str:
    """A human-readable name for the file's CRS, e.g. ``"EPSG:32613"``."""
    if meta.crs is not None:
        return meta.crs
    if is_projected(meta):
        return "a projected CRS with no EPSG code declared"
    return "a CRS with no EPSG code declared"


def is_projected(meta: CogMetadata) -> bool:
    """Whether the file's coordinates are projected (not degrees).

    Uses the GeoKeyDirectory model type when the file declares one. Otherwise
    falls back to the extent: a file whose georeferenced corners lie outside
    +/-180 x +/-90 cannot be in degrees.
    """
    if meta.model_type is not None:
        return meta.model_type == 1
    gt = meta.geotransform
    if gt is None:
        return False
    origin_x, px_w, row_rot, origin_y, col_rot, px_h = gt
    for col, row in ((0, 0), (meta.width, 0), (0, meta.height), (meta.width, meta.height)):
        x = origin_x + px_w * col + row_rot * row
        y = origin_y + col_rot * col + px_h * row
        if not _in_lonlat_range(x, y):
            return True
    return False


def looks_lonlat_bbox(bbox: Sequence[float]) -> bool:
    """Whether every coordinate of ``bbox`` is within +/-180 x +/-90."""
    min_x, min_y, max_x, max_y = bbox
    return _in_lonlat_range(min_x, min_y) and _in_lonlat_range(max_x, max_y)


def looks_lonlat_geojson(geometry: GeoJSONGeometry) -> bool:
    """Whether every vertex of ``geometry`` is within +/-180 x +/-90."""
    positions = list(_iter_geometry_positions(geometry))
    return bool(positions) and all(_in_lonlat_range(p[0], p[1]) for p in positions)


def transform_bbox(
    bbox: Sequence[float],
    src: Any,
    dst: Any,
    *,
    parameter: str,
    src_label: str,
    dst_label: str,
) -> BBox:
    """Transform ``bbox`` from ``src`` to ``dst`` (both ``pyproj.CRS``).

    The result is the densified envelope of the transformed box. A box that is
    not valid lon/lat while ``src`` is geographic (for example a UTM box with
    ``crs="EPSG:4326"``) is rejected rather than silently read as something else.
    """
    if src.is_geographic and not looks_lonlat_bbox(bbox):
        raise ValidationError(
            f"{parameter} bbox {list(bbox)} is not valid in {src_label}: longitude "
            "must be within -180..180 and latitude within -90..90. If the box is "
            f"already in the file's CRS ({dst_label}), omit crs.",
            source=_SOURCE,
            detail={"parameter": parameter},
        )
    from pyproj import Transformer
    from pyproj.exceptions import ProjError

    try:
        transformer = Transformer.from_crs(src, dst, always_xy=True)
        out = transformer.transform_bounds(*bbox, densify_pts=21)
    except (ProjError, ValueError) as exc:
        raise ValidationError(
            f"could not transform {parameter} bbox {list(bbox)} from {src_label} "
            f"to {dst_label}: {exc}",
            source=_SOURCE,
            detail={"parameter": parameter},
        ) from exc
    if not all(math.isfinite(v) for v in out):
        raise ValidationError(
            f"{parameter} bbox {list(bbox)} has no valid position in {dst_label} "
            f"when transformed from {src_label}",
            source=_SOURCE,
            detail={"parameter": parameter},
        )
    return (float(out[0]), float(out[1]), float(out[2]), float(out[3]))


def bbox_to_file_crs(
    bbox: Sequence[float], crs: str, meta: CogMetadata, *, parameter: str
) -> BBox:
    """Transform ``bbox`` given in ``crs`` into the file's CRS (a no-op when equal)."""
    src = parse_crs(crs, parameter=parameter)
    dst = file_crs(meta, parameter=parameter)
    if src == dst:
        return (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    return transform_bbox(
        bbox,
        src,
        dst,
        parameter=parameter,
        src_label=crs.strip(),
        dst_label=file_crs_label(meta),
    )


def zones_to_file_crs(
    zones: FeatureCollection, crs: str, meta: CogMetadata, *, parameter: str
) -> FeatureCollection:
    """Transform ``zones`` given in ``crs`` into the file's CRS (unchanged when equal)."""
    src = parse_crs(crs, parameter=parameter)
    dst = file_crs(meta, parameter=parameter)
    if src == dst:
        return zones
    return transform_zones(
        zones,
        src,
        dst,
        parameter=parameter,
        src_label=crs.strip(),
        dst_label=file_crs_label(meta),
    )


def transform_zones(
    zones: FeatureCollection,
    src: Any,
    dst: Any,
    *,
    parameter: str,
    src_label: str,
    dst_label: str,
) -> FeatureCollection:
    """Return a new collection with every zone vertex transformed ``src`` -> ``dst``.

    Feature properties are kept, ``GeometryCollection`` members are recursed
    into, and the input is never mutated. Vertices that are not valid lon/lat
    while ``src`` is geographic are rejected.
    """
    if src.is_geographic:
        for feature in zones.features:
            if feature.geometry is not None and not all(
                _in_lonlat_range(p[0], p[1])
                for p in _iter_geometry_positions(feature.geometry)
            ):
                raise ValidationError(
                    f"zones are not valid in {src_label}: longitude must be within "
                    "-180..180 and latitude within -90..90. If the zones are "
                    f"already in the raster's CRS ({dst_label}), omit crs.",
                    source=_SOURCE,
                    detail={"parameter": parameter},
                )
    from pyproj import Transformer

    transformer = Transformer.from_crs(src, dst, always_xy=True)

    def fn(x: float, y: float) -> Tuple[float, float]:
        nx, ny = transformer.transform(x, y)
        if not (math.isfinite(nx) and math.isfinite(ny)):
            raise ValidationError(
                f"zone vertex ({x}, {y}) has no valid position in {dst_label} "
                f"when transformed from {src_label}",
                source=_SOURCE,
                detail={"parameter": parameter},
            )
        return float(nx), float(ny)

    features: List[Feature] = []
    for feature in zones.features:
        geometry = feature.geometry
        features.append(
            Feature(
                type=feature.type,
                geometry=None if geometry is None else _transform_geometry(geometry, fn),
                properties=dict(feature.properties),
            )
        )
    return FeatureCollection(type=zones.type, features=features)


def lonlat_window_message(bbox: Sequence[float], meta: CogMetadata) -> str:
    """The error text for a lon/lat-looking window box on a projected file."""
    if meta.crs is None:
        return (
            f"geo window {list(bbox)} looks like longitude/latitude, but this file "
            f"is in {file_crs_label(meta)}, so crs can't be applied. Convert the box "
            "into the file's coordinates, for example with geo-ops transform_crs."
        )
    return (
        f"geo window {list(bbox)} looks like longitude/latitude, but this file is "
        f'in {meta.crs}. Pass "crs": "EPSG:4326" in the window to have it '
        "transformed, or convert the box with geo-ops transform_crs."
    )


def lonlat_zone_hint(meta: CogMetadata) -> str:
    """The ``ZoneStat.hint`` for lon/lat-looking zones on a projected raster."""
    if meta.crs is None:
        return (
            "zones look like longitude/latitude, but this raster is in "
            f"{file_crs_label(meta)}, so no raster cells fell inside them. Convert "
            "the zones into the raster's coordinates, for example with geo-ops "
            "transform_crs."
        )
    return (
        "zones look like longitude/latitude, but this raster is in "
        f"{meta.crs}, so no raster cells fell inside them. Pass "
        'crs="EPSG:4326" to have the zones transformed, or convert them with '
        "geo-ops transform_crs."
    )


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _in_lonlat_range(x: float, y: float) -> bool:
    return -180.0 <= x <= 180.0 and -90.0 <= y <= 90.0


def _is_position(value: object) -> bool:
    return (
        isinstance(value, (list, tuple))
        and len(value) >= 2
        and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in value[:2]
        )
    )


def _iter_positions(coords: object) -> Iterator[Sequence[float]]:
    if _is_position(coords):
        yield coords  # type: ignore[misc]
    elif isinstance(coords, (list, tuple)):
        for item in coords:
            yield from _iter_positions(item)


def _iter_geometry_positions(geometry: GeoJSONGeometry) -> Iterator[Sequence[float]]:
    if geometry.type == "GeometryCollection":
        for member in geometry.geometries or []:
            yield from _iter_geometry_positions(member)
        return
    yield from _iter_positions(geometry.coordinates)


def _transform_coords(
    coords: object, fn: Callable[[float, float], Tuple[float, float]]
) -> object:
    if _is_position(coords):
        nx, ny = fn(coords[0], coords[1])  # type: ignore[index]
        return [nx, ny, *list(coords[2:])]  # type: ignore[index]
    if isinstance(coords, (list, tuple)):
        return [_transform_coords(c, fn) for c in coords]
    raise ValidationError(
        "zone coordinates are not a valid GeoJSON position structure",
        source=_SOURCE,
        detail={"parameter": "zones"},
    )


def _transform_geometry(
    geometry: GeoJSONGeometry, fn: Callable[[float, float], Tuple[float, float]]
) -> GeoJSONGeometry:
    if geometry.type == "GeometryCollection":
        return GeoJSONGeometry(
            type="GeometryCollection",
            geometries=[_transform_geometry(m, fn) for m in geometry.geometries or []],
        )
    if geometry.coordinates is None:
        return GeoJSONGeometry(type=geometry.type, coordinates=None)
    return GeoJSONGeometry(
        type=geometry.type, coordinates=_transform_coords(geometry.coordinates, fn)
    )
