"""Cloud-Optimized GeoTIFF (COG) conversion for ``geo-formats`` (Req 8.4, 12.2).

This module holds :func:`to_cog`, the engine behind ``geo-formats``'s ``to_cog``
MCP tool. It reads a source raster at ``src_href`` and writes a
**Cloud-Optimized GeoTIFF** to ``dst_href`` using rasterio's ``COG`` driver:
internally tiled, with overviews when the raster is large enough to warrant
them (Requirement 8.4 — "with overviews").

The conversion is a GDAL ``CreateCopy`` into the COG driver, so GDAL copies the
raster block by block and memory stays within GDAL's block cache
(``GDAL_CACHEMAX``, 5% of RAM unless the operator sets it) however large the
raster is. A source whose header declares more than ``GEO_FORMATS_MAX_COG_VALUES``
values (width x height x bands, default 1,073,741,824) is refused before any
pixel is read, which bounds the time and disk a single call can use; a sparse
GeoTIFF of a few KB can declare billions of pixels.

The conversion is **lossless** (DEFLATE compression, no lossy quantization), so
converting a raster to COG and reading it back yields, for every band, pixel
values exactly equal to the source — including nodata-flagged pixels (design
Property 2 / Requirements 12.2, 15.3).

Sources and outputs follow :mod:`geo_formats.hrefs` (security review 0-P1):
the source is a regular local file, an ``s3://`` object read anonymously
unless the operator opts in, or a public ``http(s)://`` URL downloaded through
the address guard, each capped at ``GEO_FORMATS_MAX_DOWNLOAD_BYTES``. It is
opened only with the drivers in :data:`SOURCE_DRIVERS`, none of which can name
URLs or other files that GDAL would then open itself. The output is a local
path (an existing one must be a regular file) or ``s3://<bucket>/<key>``.

Failure handling follows the cloud-optimized-formats contract (Requirement
12.7): if writing the output fails for any reason, the conversion **aborts**,
**removes any partial output** it created at ``dst_href`` (so a half-written COG
never lingers), and raises a ``geo_common`` ``Error_Taxonomy`` error. Malformed
inputs (missing/unreadable source) raise a taxonomy
:class:`~geo_common.errors.ValidationError`; write/I-O failures raise an
:class:`~geo_common.errors.UpstreamError` retaining the original detail.
"""

from __future__ import annotations

import os
from typing import Optional

import httpx

from geo_common.errors import GeoError, UpstreamError, ValidationError

from geo_formats._netguard import positive_int_from_env
from geo_formats.hrefs import HrefPolicy, classify_destination, source_copy
from geo_formats.models import FormatResult

__all__ = [
    "to_cog",
    "DEFAULT_COG_BLOCKSIZE",
    "DEFAULT_COG_COMPRESS",
    "SOURCE_DRIVERS",
    "DEFAULT_MAX_COG_VALUES",
    "MAX_COG_VALUES_ENV",
    "cog_value_budget",
]

#: COG internal tile size. 512 is the rasterio/GDAL COG default; tiling is what
#: makes partial/windowed reads from object storage efficient.
DEFAULT_COG_BLOCKSIZE: int = 512

#: Lossless compression for the output. DEFLATE keeps the round-trip pixel-exact
#: (Property 2) while still shrinking the file.
DEFAULT_COG_COMPRESS: str = "DEFLATE"

#: GDAL drivers a source raster may be opened with. GDAL's autodetection would
#: also accept VRT, WMS, WMTS and similar documents whose content names URLs,
#: ``/vsi...`` objects or other local files that GDAL then opens itself,
#: outside the address guard and with its own credential chain. These formats
#: hold their pixels in the file. JPEG 2000 and netCDF are left out because
#: their metadata can reference external resources.
SOURCE_DRIVERS = ("GTiff", "PNG", "JPEG", "HFA", "AAIGrid", "BMP", "GIF")

#: Default limit on the source's declared size, width x height x bands:
#: 32768 x 32768 values. A full 4-band Sentinel-2 tile (10980 x 10980 x 4,
#: 482 M values) fits. The copy streams, so this bounds time and disk, not
#: memory.
DEFAULT_MAX_COG_VALUES = 1_073_741_824
#: Environment variable that overrides :data:`DEFAULT_MAX_COG_VALUES`.
MAX_COG_VALUES_ENV = "GEO_FORMATS_MAX_COG_VALUES"


def cog_value_budget(
    env=None, *, source: str = "geo-formats"
) -> int:
    """Return the source size limit from ``GEO_FORMATS_MAX_COG_VALUES``.

    Unset or blank means :data:`DEFAULT_MAX_COG_VALUES`; anything that is not a
    positive integer raises :class:`~geo_common.errors.ValidationError` naming
    the variable.
    """
    return positive_int_from_env(
        MAX_COG_VALUES_ENV, DEFAULT_MAX_COG_VALUES, env=env, source=source
    )


def to_cog(
    src_href: str,
    dst_href: str,
    *,
    overviews: bool = True,
    blocksize: int = DEFAULT_COG_BLOCKSIZE,
    compress: str = DEFAULT_COG_COMPRESS,
    source: str = "geo-formats",
    policy: Optional[HrefPolicy] = None,
    transport: Optional[httpx.BaseTransport] = None,
    max_values: Optional[int] = None,
) -> FormatResult:
    """Convert the raster at ``src_href`` to a COG at ``dst_href`` (Req 8.4, 12.2).

    Reads every band of the source and writes a Cloud-Optimized GeoTIFF that
    preserves the source dtype, band count, CRS, geotransform and nodata value.
    When ``overviews`` is true the COG driver adds reduced-resolution overviews
    as the raster size warrants (a raster smaller than one tile legitimately
    has none); when false, no overviews are written.

    Returns a :class:`FormatResult` describing the written output. Raises a
    taxonomy :class:`~geo_common.errors.ValidationError` for a missing or
    unreadable source, and (after removing any partial output) an
    :class:`~geo_common.errors.UpstreamError` if writing the COG fails
    (Requirement 12.7).

    ``policy`` (default :meth:`HrefPolicy.from_env`) controls S3 credentials,
    the download cap and which non-public hosts may be fetched; ``transport``
    replaces the guarded HTTP transport (tests only). A refused host raises
    :class:`~geo_formats._netguard.BlockedAddressError` and an oversized
    source :class:`~geo_formats._netguard.ResponseTooLargeError`.

    ``max_values`` (default :func:`cog_value_budget`) limits the source's
    declared width x height x bands; a larger source raises
    :class:`~geo_common.errors.ValidationError` before any pixel is read.
    """
    from rasterio.errors import RasterioError, RasterioIOError
    from rasterio.shutil import copy as rio_copy

    if not src_href:
        raise ValidationError(
            "to_cog requires a non-empty src_href", source=source,
            detail={"parameter": "src_href"},
        )
    if not dst_href:
        raise ValidationError(
            "to_cog requires a non-empty dst_href", source=source,
            detail={"parameter": "dst_href"},
        )

    dst_kind, dst_target = classify_destination(
        dst_href, parameter="dst_href", source=source
    )
    if policy is None:
        policy = HrefPolicy.from_env(source=source)
    if max_values is None:
        max_values = cog_value_budget(source=source)
    elif isinstance(max_values, bool) or not isinstance(max_values, int) or max_values <= 0:
        raise ValidationError(
            "max_values must be a positive integer, got %r" % (max_values,),
            source=source,
            detail={"parameter": "max_values"},
        )

    # --- Read the source raster (malformed/unreadable source -> validation). ---
    with source_copy(
        src_href,
        parameter="src_href",
        policy=policy,
        source=source,
        transport=transport,
    ) as src_path:
        try:
            src = _open_source(src_path)
        except (RasterioIOError, OSError) as exc:
            text = (str(exc) or type(exc).__name__).replace(src_path, src_href)
            raise ValidationError(
                "could not open source raster %r: %s (to_cog reads %s sources)"
                % (src_href, text, ", ".join(SOURCE_DRIVERS)),
                source=source,
                detail={"parameter": "src_href", "src_href": src_href},
                original=text,
            ) from exc
        with src:
            band_count = src.count
            src_nodata = src.nodata
            _check_size(src, src_href=src_href, max_values=max_values, source=source)

            # --- Stream the COG, removing any partial output on failure (Req 12.7). ---
            # GDAL CreateCopy reads and writes block by block, so the raster is
            # never held in memory as a whole. The COG driver handles tiling
            # and overviews itself.
            existed_before = os.path.exists(dst_target)
            try:
                rio_copy(
                    src,
                    dst_target,
                    driver="COG",
                    BLOCKSIZE=blocksize,
                    COMPRESS=compress,
                    OVERVIEWS="AUTO" if overviews else "NONE",
                )
                overview_count = _overview_count(dst_target)
            except GeoError:
                _remove_partial(dst_target, existed_before=existed_before)
                raise
            except (RasterioError, RasterioIOError, OSError, ValueError) as exc:
                _remove_partial(dst_target, existed_before=existed_before)
                raise UpstreamError(
                    "failed to write Cloud-Optimized GeoTIFF to %r: %s"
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
    return FormatResult(
        href=dst_href,
        fmt="COG",
        driver="COG",
        size_bytes=size_bytes,
        detail={
            "bands": band_count,
            "overviews": overview_count,
            "compress": compress,
            "blocksize": blocksize,
            "nodata": src_nodata,
        },
    )


_NOT_RECOGNIZED = "not recognized as being in a supported file format"


def _check_size(src, *, src_href: str, max_values: int, source: str) -> None:
    """Refuse a source whose header declares more than ``max_values`` values."""
    values = int(src.width) * int(src.height) * int(src.count)
    if values > max_values:
        raise ValidationError(
            "source raster %r is %d x %d pixels x %d band(s) = %s values, over "
            "the limit of %s (%s); convert a smaller raster, or ask the "
            "operator to raise the limit"
            % (
                src_href,
                src.width,
                src.height,
                src.count,
                format(values, ","),
                format(max_values, ","),
                MAX_COG_VALUES_ENV,
            ),
            source=source,
            detail={
                "parameter": "src_href",
                "values": values,
                "max_values": max_values,
                "setting": MAX_COG_VALUES_ENV,
            },
        )


def _open_source(path: str):
    """Open ``path`` with the first of :data:`SOURCE_DRIVERS` that accepts it.

    rasterio 1.5 accepts only one driver name per ``open``, so the allowed
    drivers are tried in turn; a format outside the list is never opened. If
    none accepts the file, the error of a driver that recognized it but failed
    is raised, else the "not recognized" error.
    """
    import rasterio
    from rasterio.errors import RasterioIOError

    errors = []
    for name in SOURCE_DRIVERS:
        try:
            return rasterio.open(path, driver=name)
        except (RasterioIOError, OSError) as exc:
            errors.append(exc)
    for exc in errors:
        if _NOT_RECOGNIZED not in str(exc):
            raise exc
    raise errors[0]


def _overview_count(href: str) -> int:
    """Return the number of overview levels on band 1 of the written COG."""
    import rasterio

    try:
        with rasterio.open(href) as ds:
            if ds.count >= 1:
                return len(ds.overviews(1))
    except Exception:  # pragma: no cover - best-effort summary only
        return 0
    return 0


def _remove_partial(dst_href: str, *, existed_before: bool) -> None:
    """Remove a partially written output created by a failed conversion.

    Only removes ``dst_href`` when this call created it (it did not exist before
    the conversion began), so a pre-existing file is never destroyed by a failed
    overwrite attempt. Best-effort: cleanup failures are swallowed so the
    original taxonomy error is the one that surfaces.
    """
    if existed_before:
        return
    try:
        if os.path.exists(dst_href):
            os.remove(dst_href)
    except OSError:  # pragma: no cover - cleanup is best-effort
        pass
