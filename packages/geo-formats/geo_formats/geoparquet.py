"""GeoParquet conversion for ``geo-formats`` (Requirements 8.5, 12.3).

This module holds :func:`to_geoparquet`, the engine behind ``geo-formats``'s
``to_geoparquet`` MCP tool. It accepts a vector dataset — either an in-memory
GeoJSON :class:`~geo_formats.models.FeatureCollection` (or equivalent mapping),
a local path to an existing ``.geojson``/``.parquet`` source, or an
``s3://`` / ``https://`` href — and writes a **GeoParquet** file to ``dst_href`` via GeoPandas
(which embeds the GeoParquet ``geo`` metadata and stores geometries as WKB).

Accepting a path/href (not just inline features) lets a large vector produced by
an earlier step be referenced by location instead of pasted inline.

The conversion is exact: converting a vector dataset to GeoParquet and reading
it back preserves the feature count, the geometries coordinate-for-coordinate,
and every attribute value (design Property 3 / Requirements 12.3, 15.4).

Path and href sources follow :mod:`geo_formats.hrefs` (security review
0-P1): a local source must be a regular file, an ``s3://`` object is read
anonymously unless the operator opts in, and an ``http(s)://`` URL is
downloaded through the address guard, each capped at
``GEO_FORMATS_MAX_DOWNLOAD_BYTES``. Other schemes (``gs://``, ``az://`` …)
are refused. The output is a local path (an existing one must be a regular
file) or ``s3://<bucket>/<key>``.

Failure handling mirrors :mod:`geo_formats.cog` and the cloud-optimized-formats
contract (Requirement 12.7): a write failure aborts, removes any partial output
created at ``dst_href``, and raises a ``geo_common`` ``Error_Taxonomy`` error.
Malformed inputs raise a taxonomy
:class:`~geo_common.errors.ValidationError`.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Union

import httpx

from geo_common.errors import GeoError, UpstreamError, ValidationError

from geo_formats.hrefs import HrefPolicy, classify_destination, source_copy
from geo_formats.models import FeatureCollection, FormatResult

__all__ = ["to_geoparquet", "DEFAULT_CRS"]

#: GeoJSON's coordinate reference system is WGS 84 lon/lat by specification, so
#: in-memory feature collections without an explicit CRS are written as
#: EPSG:4326.
DEFAULT_CRS: str = "EPSG:4326"

#: The accepted in-memory source types for :func:`to_geoparquet`.
SourceType = Union[FeatureCollection, Dict[str, Any], str]


def to_geoparquet(
    src: SourceType,
    dst_href: str,
    *,
    crs: Optional[str] = None,
    source: str = "geo-formats",
    policy: Optional[HrefPolicy] = None,
    transport: Optional[httpx.BaseTransport] = None,
) -> FormatResult:
    """Convert a vector dataset ``src`` to GeoParquet at ``dst_href`` (Req 8.5).

    ``src`` may be a :class:`FeatureCollection` (or a GeoJSON
    ``FeatureCollection`` mapping), or a path/href to an existing ``.parquet``
    or ``.geojson``/``.json`` file — a regular local file, an ``s3://``
    object (read anonymously unless the operator opts in) or a public
    ``http(s)://`` URL (downloaded through the address guard). The written
    file is a valid
    GeoParquet (geometry stored as WKB with embedded ``geo`` metadata) whose
    round-trip preserves feature count, geometries, and attributes exactly
    (Property 3).

    Returns a :class:`FormatResult`. Raises a taxonomy
    :class:`~geo_common.errors.ValidationError` for malformed input, and (after
    removing any partial output) an :class:`~geo_common.errors.UpstreamError`
    if writing the GeoParquet fails (Requirement 12.7).

    ``policy`` (default :meth:`HrefPolicy.from_env`) and ``transport``
    (tests only) apply to a path/href ``src`` as in
    :func:`geo_formats.cog.to_cog`.
    """
    if not dst_href:
        raise ValidationError(
            "to_geoparquet requires a non-empty dst_href", source=source,
            detail={"parameter": "dst_href"},
        )

    dst_kind, dst_target = classify_destination(
        dst_href, parameter="dst_href", source=source
    )
    if isinstance(src, str) and policy is None:
        policy = HrefPolicy.from_env(source=source)
    gdf = _to_geodataframe(
        src, crs=crs, source=source, policy=policy, transport=transport
    )

    existed_before = os.path.exists(dst_target)
    try:
        gdf.to_parquet(dst_target)
    except GeoError:
        _remove_partial(dst_target, existed_before=existed_before)
        raise
    except Exception as exc:
        _remove_partial(dst_target, existed_before=existed_before)
        raise UpstreamError(
            "failed to write GeoParquet to %r: %s"
            % (dst_href, str(exc) or type(exc).__name__),
            source=source,
            detail={"dst_href": dst_href},
            original=str(exc) or type(exc).__name__,
        ) from exc

    size_bytes = (
        os.path.getsize(dst_target)
        if dst_kind == "local" and os.path.exists(dst_target)
        else None
    )
    attribute_columns = [c for c in gdf.columns if c != gdf.geometry.name]
    return FormatResult(
        href=dst_href,
        fmt="GeoParquet",
        driver="Parquet",
        size_bytes=size_bytes,
        detail={
            "feature_count": int(len(gdf)),
            "columns": attribute_columns,
            "crs": str(gdf.crs) if gdf.crs is not None else None,
        },
    )


def _to_geodataframe(
    src: SourceType,
    *,
    crs: Optional[str],
    source: str,
    policy: Optional[HrefPolicy] = None,
    transport: Optional[httpx.BaseTransport] = None,
):
    """Build a GeoDataFrame from the accepted ``src`` forms."""
    import geopandas as gpd

    # A path to an existing dataset.
    if isinstance(src, str):
        if policy is None:
            policy = HrefPolicy.from_env(source=source)
        return _read_path(src, source=source, policy=policy, transport=transport)

    # A pydantic FeatureCollection or a GeoJSON mapping.
    if isinstance(src, FeatureCollection):
        features = [f.model_dump() for f in src.features]
    elif isinstance(src, dict):
        if src.get("type") != "FeatureCollection" or "features" not in src:
            raise ValidationError(
                "mapping source must be a GeoJSON FeatureCollection",
                source=source,
                detail={"parameter": "src"},
            )
        features = list(src.get("features") or [])
    else:
        raise ValidationError(
            "unsupported src type %r for to_geoparquet" % type(src).__name__,
            source=source,
            detail={"parameter": "src"},
        )

    geometries, records = _materialize_features(features, source=source)
    gdf = gpd.GeoDataFrame(
        records,
        geometry=geometries,
        crs=crs or DEFAULT_CRS,
    )
    return gdf


def _materialize_features(features: List[Dict[str, Any]], *, source: str):
    """Turn GeoJSON features into shapely geometries plus attribute records."""
    from shapely.geometry import shape

    geometries = []
    records: List[Dict[str, Any]] = []
    for idx, feat in enumerate(features):
        geom_mapping = feat.get("geometry") if isinstance(feat, dict) else None
        if geom_mapping is None:
            geometries.append(None)
        else:
            try:
                geometries.append(shape(geom_mapping))
            except (AttributeError, KeyError, TypeError, ValueError) as exc:
                raise ValidationError(
                    "feature %d has a malformed geometry: %s"
                    % (idx, str(exc) or type(exc).__name__),
                    source=source,
                    detail={"feature_index": idx},
                    original=str(exc) or type(exc).__name__,
                ) from exc
        props = feat.get("properties") if isinstance(feat, dict) else None
        records.append(dict(props) if isinstance(props, dict) else {})
    return geometries, records


_VECTOR_SUFFIXES = (".parquet", ".geojson", ".json")


def _extension(path: str) -> str:
    """Lowercased ``path``, ignoring any URL query string (for suffix checks)."""
    return path.split("?", 1)[0].lower()


def _read_path(
    path: str,
    *,
    source: str,
    policy: HrefPolicy,
    transport: Optional[httpx.BaseTransport] = None,
):
    """Read an existing ``.parquet``/``.geojson``/``.json`` source (local or remote).

    :func:`~geo_formats.hrefs.source_copy` decides what may be read: a local
    path must be a regular file, and an ``s3://`` or ``http(s)://`` source is
    copied to a temporary file first (anonymous S3 unless the operator opts
    in, guarded HTTP, size-capped). Other schemes are refused.
    """
    lower = _extension(path)
    if not lower.endswith(_VECTOR_SUFFIXES):
        if _is_missing_local(path):
            raise ValidationError(
                "source path %r does not exist" % path, source=source,
                detail={"parameter": "src", "src": path},
            )
        raise ValidationError(
            "unsupported source extension for %r (expected .parquet/.geojson/.json)"
            % path,
            source=source,
            detail={"parameter": "src", "src": path},
        )
    if _is_missing_local(path):
        raise ValidationError(
            "source path %r does not exist" % path, source=source,
            detail={"parameter": "src", "src": path},
        )
    with source_copy(
        path, parameter="src", policy=policy, source=source, transport=transport
    ) as local:
        return _read_local(local, href=path, source=source)


def _is_missing_local(path: str) -> bool:
    """Whether ``path`` is a plain local path that does not exist."""
    import urllib.parse

    scheme = urllib.parse.urlsplit(path).scheme
    return (not scheme or len(scheme) == 1) and not os.path.lexists(path)


def _read_local(local: str, *, href: str, source: str):
    """Read the local copy ``local`` of ``href`` into a GeoDataFrame."""
    import geopandas as gpd

    lower = _extension(href)
    try:
        if lower.endswith(".parquet"):
            return gpd.read_parquet(local)
        with open(local, "r", encoding="utf-8") as fh:
            mapping = json.load(fh)
        return _to_geodataframe(mapping, crs=None, source=source)
    except GeoError:
        raise
    except Exception as exc:
        text = (str(exc) or type(exc).__name__).replace(local, href)
        raise ValidationError(
            "could not read vector source %r: %s" % (href, text),
            source=source,
            detail={"parameter": "src", "src": href},
            original=text,
        ) from exc


def _remove_partial(dst_href: str, *, existed_before: bool) -> None:
    """Remove a partially written GeoParquet created by a failed conversion.

    Only removes ``dst_href`` when this call created it, mirroring
    :func:`geo_formats.cog._remove_partial` (Requirement 12.7).
    """
    if existed_before:
        return
    try:
        if os.path.exists(dst_href):
            os.remove(dst_href)
    except OSError:  # pragma: no cover - cleanup is best-effort
        pass
