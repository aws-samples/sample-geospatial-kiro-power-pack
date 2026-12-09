"""Format validation for ``geo-formats`` (design.md "Pillar B").

This module holds :func:`validate_format`, the engine behind ``geo-formats``'s
``validate_format`` MCP tool. It checks that the output at ``href`` is actually
a well-formed instance of the claimed format:

* ``"COG"`` — a GeoTIFF that opens, is **internally tiled** (the defining COG
  property that enables partial reads), and carries georeferencing. Overviews
  are reported but not required, since a raster smaller than one tile
  legitimately has none.
* ``"GeoParquet"`` — a Parquet file that opens and carries the GeoParquet
  ``geo`` metadata key in its schema (geometry stored as WKB).

It returns a :class:`~geo_formats.models.FormatValidity` with a ``valid`` flag
and a ``reason`` that is non-empty exactly when the output is not a valid
instance of the requested format. An unknown ``fmt`` is rejected with a
taxonomy :class:`~geo_common.errors.ValidationError`.

Which hrefs are read, and how, is decided by :mod:`geo_formats.hrefs`: local
paths and ``file://`` URIs must name a regular file, ``s3://`` is read
anonymously unless the operator opts in to AWS credentials, ``http(s)://`` is
downloaded through the address guard with a size cap, and other schemes are
refused.
"""

from __future__ import annotations

import contextlib
import urllib.parse
from typing import Any, Callable, Dict, Optional

import httpx

from geo_common.errors import ValidationError

from geo_formats.hrefs import (
    HrefPolicy,
    classify_href,
    fetched_copy,
    local_file_problem,
)
from geo_formats.models import FormatValidity

__all__ = ["validate_format", "SUPPORTED_FORMATS"]

#: Canonical (lower-cased) format names :func:`validate_format` understands.
SUPPORTED_FORMATS = ("cog", "geoparquet")

_FMT_LABEL = {"cog": "COG", "geoparquet": "GeoParquet"}


def validate_format(
    href: str,
    fmt: str,
    *,
    source: str = "geo-formats",
    policy: Optional[HrefPolicy] = None,
    transport: Optional[httpx.BaseTransport] = None,
) -> FormatValidity:
    """Validate that ``href`` is a well-formed instance of ``fmt``.

    ``fmt`` is matched case-insensitively against :data:`SUPPORTED_FORMATS`
    (``"COG"`` / ``"GeoParquet"``). Returns a
    :class:`~geo_formats.models.FormatValidity`; raises a taxonomy
    :class:`~geo_common.errors.ValidationError` when ``fmt`` is unknown,
    ``href`` is empty or ``href`` uses a scheme other than a local path,
    ``file://``, ``s3://`` or ``http(s)://``.

    ``policy`` (default :meth:`HrefPolicy.from_env`) controls S3 credentials,
    the download cap and which non-public hosts may be fetched. A refused host
    raises :class:`~geo_formats._netguard.BlockedAddressError` and an
    oversized download raises
    :class:`~geo_formats._netguard.ResponseTooLargeError`. ``transport``
    replaces the guarded HTTP transport (tests only).
    """
    if not href:
        raise ValidationError(
            "validate_format requires a non-empty href", source=source,
            detail={"parameter": "href"},
        )
    key = (fmt or "").strip().lower()
    if key not in SUPPORTED_FORMATS:
        raise ValidationError(
            "unsupported format %r (expected one of: COG, GeoParquet)" % (fmt,),
            source=source,
            detail={"parameter": "fmt", "fmt": fmt},
        )
    kind, target = classify_href(href, source=source)
    label = _FMT_LABEL[key]
    validator: Callable[..., FormatValidity] = (
        _validate_cog if key == "cog" else _validate_geoparquet
    )

    if kind == "local":
        problem = local_file_problem(target)
        if problem is not None:
            return _invalid(label, href, "could not open %s: %s" % (href, problem))
        return validator(target, href=href)

    if policy is None:
        policy = HrefPolicy.from_env(source=source)

    if kind == "s3":
        parts = urllib.parse.urlsplit(href)
        if not parts.netloc or not parts.path.lstrip("/"):
            return _invalid(label, href, "s3 href must be s3://<bucket>/<key>")
        return validator(href, href=href, unsigned_s3=not policy.use_aws_credentials)

    host = urllib.parse.urlsplit(href).hostname or href
    try:
        with fetched_copy(
            href, policy=policy, source=source, transport=transport
        ) as path:
            return validator(path, href=href)
    except httpx.HTTPStatusError as exc:
        return _invalid(
            label,
            href,
            "could not download %s: HTTP %d" % (host, exc.response.status_code),
        )
    except (httpx.HTTPError, httpx.InvalidURL) as exc:
        return _invalid(
            label,
            href,
            "could not download %s: %s" % (host, str(exc) or type(exc).__name__),
        )


def _invalid(label: str, href: str, reason: str) -> FormatValidity:
    return FormatValidity(valid=False, fmt=label, reason=reason, detail={"href": href})


def _describe(exc: BaseException, path: str, href: str) -> str:
    """Error text with any temporary-copy path replaced by the caller's href."""
    text = str(exc) or type(exc).__name__
    return text.replace(path, href) if path != href else text


def _validate_cog(path: str, *, href: str, unsigned_s3: bool = False) -> FormatValidity:
    """Validate a Cloud-Optimized GeoTIFF: opens, tiled, georeferenced.

    ``unsigned_s3`` opens an ``s3://`` path with ``AWS_NO_SIGN_REQUEST=YES``,
    so no AWS credentials are looked up or sent.

    The file is opened with the GTiff driver only. GDAL's autodetection would
    also accept WMTS, WMS and VRT documents, whose content names URLs (or
    ``/vsis3/`` objects) that GDAL then fetches itself, outside the address
    guard and with its own AWS credential chain. GTiff reads COGs and cannot
    reference external URLs, so anything else is reported as not a GeoTIFF.
    """
    import rasterio
    from rasterio.errors import RasterioError, RasterioIOError

    env = (
        rasterio.Env(AWS_NO_SIGN_REQUEST="YES")
        if unsigned_s3
        else contextlib.nullcontext()
    )
    try:
        with env:
            with rasterio.open(path, driver="GTiff") as ds:
                driver = ds.driver
                is_tiled = bool(ds.profile.get("tiled", False))
                overview_levels = len(ds.overviews(1)) if ds.count >= 1 else 0
                has_crs = ds.crs is not None
                detail: Dict[str, Any] = {
                    "driver": driver,
                    "tiled": is_tiled,
                    "overviews": overview_levels,
                    "bands": ds.count,
                    "has_crs": has_crs,
                }
    except (RasterioError, RasterioIOError, OSError) as exc:
        return _invalid(
            "COG", href, "could not open as a GeoTIFF: %s" % _describe(exc, path, href)
        )

    if driver not in ("GTiff", "COG"):
        return FormatValidity(
            valid=False,
            fmt="COG",
            reason="output is not a GeoTIFF (driver=%r)" % driver,
            detail=detail,
        )
    if not is_tiled:
        return FormatValidity(
            valid=False,
            fmt="COG",
            reason="GeoTIFF is not internally tiled (not cloud-optimized)",
            detail=detail,
        )
    return FormatValidity(valid=True, fmt="COG", reason=None, detail=detail)


def _validate_geoparquet(
    path: str, *, href: str, unsigned_s3: bool = False
) -> FormatValidity:
    """Validate a GeoParquet: opens as Parquet and carries ``geo`` metadata.

    ``unsigned_s3`` reads an ``s3://`` path through an anonymous
    ``pyarrow.fs.S3FileSystem`` in the bucket's own region.
    """
    try:
        import pyarrow.fs as pafs
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - pyarrow is a declared dep
        return _invalid(
            "GeoParquet", href, "pyarrow is required to validate GeoParquet: %s" % exc
        )

    try:
        if unsigned_s3:
            parts = urllib.parse.urlsplit(path)
            bucket, key = parts.netloc, parts.path.lstrip("/")
            fs = pafs.S3FileSystem(
                anonymous=True, region=pafs.resolve_s3_region(bucket)
            )
            schema = pq.read_schema("%s/%s" % (bucket, key), filesystem=fs)
        else:
            schema = pq.read_schema(path)
    except Exception as exc:
        return _invalid(
            "GeoParquet",
            href,
            "could not open as Parquet: %s" % _describe(exc, path, href),
        )

    metadata = schema.metadata or {}
    has_geo = b"geo" in metadata
    detail = {
        "columns": [field.name for field in schema],
        "has_geo_metadata": has_geo,
    }
    if not has_geo:
        return FormatValidity(
            valid=False,
            fmt="GeoParquet",
            reason="Parquet file is missing the GeoParquet 'geo' metadata key",
            detail=detail,
        )
    return FormatValidity(valid=True, fmt="GeoParquet", reason=None, detail=detail)
