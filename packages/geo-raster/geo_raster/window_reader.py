"""``read_window`` and ``band_math`` for ``geo-raster`` (Reqs 7.2, 7.12, 12.1).

This module ties the COG byte-range engine (:mod:`geo_raster.cog`) to the
windowed-imagery public capabilities:

* :func:`read_window` — return only the pixels inside a requested window of a
  Cloud-Optimized GeoTIFF, reading only the overlapping tiles' byte ranges
  directly from S3/HTTP, never copying the full asset (Requirements 7.2, 12.1).
* :func:`band_math` — evaluate an NDVI/NDWI/NBR-style expression over a windowed
  read, either over the bands of one file (``asset_href``) or over separate
  single-band files bound to tokens (``assets``).

The production byte-range reader (:class:`~geo_raster.reader.HttpRangeReader`)
and the ``s3://`` resolution are shared with :mod:`geo_raster.reader`, so reads
inherit the Power Pack's retry/backoff and 30-second timeout.

Every user-supplied parameter is validated **before** any byte-range read, and
malformed parameters raise the shared ``Error_Taxonomy``
:class:`~geo_common.errors.ValidationError` (Requirement 7.12).

Responses are bounded by a **value budget**: a window may return at most
:data:`DEFAULT_MAX_WINDOW_VALUES` values (width x height x bands returned for
``read_window``; width x height for ``band_math``, which returns one band),
overridable with the ``GEO_RASTER_MAX_WINDOW_VALUES`` environment variable. The
check runs after the window is resolved and before any tile is fetched.

A :class:`~geo_raster.window_models.GeoWindow` box is in the file's CRS unless
the window names its own ``crs``; then it is transformed (see
:mod:`geo_raster.crs_support`).
"""

from __future__ import annotations

import ast
import math
import os
import re
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union
from urllib.parse import urlsplit

from pydantic import ValidationError as PydanticValidationError

from geo_common.errors import ValidationError
from geo_common.http import HttpClient

from geo_raster.cog import ByteRangeReader, CogMetadata, CogReader
from geo_raster.crs_support import (
    bbox_to_file_crs,
    is_projected,
    looks_lonlat_bbox,
    lonlat_window_message,
    parse_crs,
)
from geo_raster.reader import DEFAULT_S3_REGION, HttpRangeReader
from geo_raster.window_models import GeoWindow, PixelWindow, RasterArray

__all__ = [
    "read_window",
    "band_math",
    "resolve_pixel_window",
    "window_value_budget",
    "zonal_value_budget",
    "DEFAULT_MAX_WINDOW_VALUES",
    "MAX_WINDOW_VALUES_ENV",
    "DEFAULT_MAX_ZONAL_VALUES",
    "MAX_ZONAL_VALUES_ENV",
    "DEFAULT_S3_REGION",
]

#: A window argument may be given as a typed model or a plain mapping.
WindowArg = Union[PixelWindow, GeoWindow, Dict[str, object]]

#: Default value budget: 512 x 512 values, about 2 MB of uint16 JSON.
DEFAULT_MAX_WINDOW_VALUES = 262_144
#: Environment variable that overrides :data:`DEFAULT_MAX_WINDOW_VALUES`.
MAX_WINDOW_VALUES_ENV = "GEO_RASTER_MAX_WINDOW_VALUES"
#: Default zonal value budget: the union window of the zones may hold at most
#: 2048 x 2048 pixels (a 20 km square of Sentinel-2 10 m pixels). The zonal
#: tools hold the window as Python floats, so their memory grows with it:
#: measured peak RSS is about 170 bytes per window value for
#: ``zonal_statistics`` and about 250 for a two-asset ``zonal_band_math``,
#: i.e. about 0.75 GiB and 1.05 GiB for one call at this default (766 and
#: 1,080 MiB measured; uint16 512 x 512-tile COGs, Python 3.12). Parallel
#: calls add up, so the default stays small; raise it on larger hosts.
DEFAULT_MAX_ZONAL_VALUES = 4_194_304
#: Environment variable that overrides :data:`DEFAULT_MAX_ZONAL_VALUES`.
MAX_ZONAL_VALUES_ENV = "GEO_RASTER_MAX_ZONAL_VALUES"

_SOURCE = "geo-raster"
_BAND_TOKEN = re.compile(r"^B(\d+)$")
#: A band token for the multi-file tools: ``B<digits>`` plus one optional
#: uppercase letter (Sentinel-2's ``B8A``).
_TOKEN_RE = re.compile(r"^B(\d+)([A-Z]?)$")


async def read_window(
    *,
    asset_href: str,
    window: WindowArg,
    bands: Optional[Sequence[int]] = None,
    http: Optional[HttpClient] = None,
    region: str = DEFAULT_S3_REGION,
    reader: Optional[ByteRangeReader] = None,
    max_values: Optional[int] = None,
) -> RasterArray:
    """Return only the pixels inside ``window`` of a COG asset (Req 7.2, 12.1).

    Parameters
    ----------
    asset_href:
        ``s3://<bucket>/<key>`` or ``http(s)://...`` location of the COG asset.
    window:
        A :class:`~geo_raster.window_models.PixelWindow`,
        :class:`~geo_raster.window_models.GeoWindow`, or an equivalent mapping. A
        GeoWindow is resolved to pixels via the asset's georeferencing; its box
        is in the file's CRS unless the window gives ``crs``.
    bands:
        Optional list of 1-based band indices to return; defaults to every band.
    http:
        Optional shared :class:`HttpClient`; created and closed for the call
        when omitted (ignored when an explicit ``reader`` is supplied).
    region:
        AWS region used to resolve ``s3://`` URIs (default ``us-east-1``).
    reader:
        Optional pre-built :class:`~geo_raster.cog.ByteRangeReader` (used by
        tests with an in-memory asset); bypasses HTTP/S3 entirely.
    max_values:
        Value budget (width x height x bands returned). ``None`` resolves
        ``GEO_RASTER_MAX_WINDOW_VALUES`` or the default of 262,144.

    Raises
    ------
    ValidationError
        For a malformed asset href, window, or band list (Requirement 7.12), or
        a window over the value budget (raised before any tile is read).
    """
    href = _validate_href(asset_href)
    win_model = _coerce_window(window)
    budget = _resolve_budget(max_values)

    meta, pixel, band_indices, data = await _read_checked(
        href=href,
        window=win_model,
        select_bands=lambda meta: _validate_bands(bands, meta, source_id=href),
        output_bands=None,
        budget=budget,
        tool="read_window",
        http=http,
        region=region,
        reader=reader,
    )
    return RasterArray(
        width=pixel.width,
        height=pixel.height,
        band_indices=band_indices,
        dtype=meta.dtype,
        nodata=meta.nodata,
        data=data,
    )


async def band_math(
    *,
    expression: str,
    window: WindowArg,
    asset_href: Optional[str] = None,
    assets: Optional[Mapping[object, str]] = None,
    http: Optional[HttpClient] = None,
    region: str = DEFAULT_S3_REGION,
    reader: Optional[ByteRangeReader] = None,
    readers: Optional[Mapping[object, ByteRangeReader]] = None,
    max_values: Optional[int] = None,
) -> RasterArray:
    """Evaluate a band-math ``expression`` over a windowed read (NDVI/NDWI/NBR).

    Exactly one of ``asset_href`` and ``assets`` binds the bands:

    * ``asset_href`` — one multi-band file; ``B<n>`` is band n of that file
      (1-based), e.g. ``"(B5 - B4) / (B5 + B4)"``. Only the referenced bands
      are read. A pixel whose denominator is zero or whose inputs are nodata
      yields the asset nodata value (or NaN when none is declared).
    * ``assets`` — one single-band file per token, e.g.
      ``{"B08": ".../B08.tif", "B04": ".../B04.tif"}``. Tokens are ``B<n>`` or
      ``B<n><letter>`` (``B8A``); the first band of each file is read. The
      files must share one pixel grid over the window (geo-raster does not
      resample). Masked pixels are NaN.

    Only the requested window's tiles are fetched (Requirements 7.2, 12.1). The
    result is a single-band :class:`RasterArray` (``band_indices == [0]``). The
    value budget counts its output, width x height.

    Raises
    ------
    ValidationError
        For a malformed href/window, an empty/unparseable expression, an
        expression that uses an unsupported operation, a referenced band that
        the asset does not have, band files on different grids, or an output
        over the value budget (Requirement 7.12).
    """
    if (asset_href is None) == (assets is None):
        both = asset_href is not None
        raise ValidationError(
            "band_math takes exactly one of asset_href (one multi-band file; B<n> "
            "is band n of it) or assets (one single-band file per token, e.g. "
            '{"B08": "<B08 href>", "B04": "<B04 href>"})'
            + ("; both were given" if both else "; neither was given"),
            source=_SOURCE,
            detail={"parameter": "assets" if both else "asset_href"},
        )
    if assets is not None:
        # Deferred import: geo_raster.zonal_band_math imports this module.
        from geo_raster.zonal_band_math import band_math_assets

        return await band_math_assets(
            assets=assets,
            expression=expression,
            window=window,
            http=http,
            region=region,
            readers=readers,
            max_values=max_values,
        )

    href = _validate_href(asset_href)
    win_model = _coerce_window(window)
    node, referenced = _parse_expression(expression, source_id=href)
    budget = _resolve_budget(max_values)

    def select_bands(meta: CogMetadata) -> List[int]:
        _check_expression_bands(node, meta, source_id=href)
        return sorted(referenced)

    meta, pixel, band_indices, data = await _read_checked(
        href=href,
        window=win_model,
        select_bands=select_bands,
        output_bands=1,
        budget=budget,
        tool="band_math",
        http=http,
        region=region,
        reader=reader,
    )

    nodata = meta.nodata
    fill = nodata if nodata is not None else math.nan
    width, height = pixel.width, pixel.height
    out: List[float] = [fill] * (width * height)

    band_grids = {b: data[band_indices.index(b)] for b in referenced}
    # Map each literal identifier in the expression (e.g. "B08", "B8") to its
    # band number, so the evaluator can look up env by the exact node.id and
    # both zero-padded and unpadded spellings resolve (not just "B<int>").
    id_to_band = {
        name.id: int(_BAND_TOKEN.match(name.id).group(1))
        for name in ast.walk(node)
        if isinstance(name, ast.Name) and _BAND_TOKEN.match(name.id)
    }
    for i in range(width * height):
        env: Dict[str, float] = {ident: band_grids[b][i] for ident, b in id_to_band.items()}
        # nodata-in -> nodata-out so masked pixels never contaminate the result.
        if nodata is not None and any(v == nodata for v in env.values()):
            out[i] = fill
            continue
        try:
            out[i] = float(_eval_node(node, env))
        except (ZeroDivisionError, ValueError):
            out[i] = fill

    return RasterArray(
        width=width,
        height=height,
        band_indices=[0],
        dtype="float64",
        nodata=None if nodata is None else float(nodata),
        data=[out],
    )


# ---------------------------------------------------------------------------
# Shared windowed read with the value budget
# ---------------------------------------------------------------------------


def window_value_budget(env: Optional[Mapping[str, str]] = None) -> int:
    """Return the value budget from ``GEO_RASTER_MAX_WINDOW_VALUES``.

    Unset or blank means :data:`DEFAULT_MAX_WINDOW_VALUES`. A value that is not
    a positive integer raises :class:`ValidationError` naming the variable, so a
    typo fails at server startup instead of silently changing the limit.
    """
    return _env_budget(MAX_WINDOW_VALUES_ENV, DEFAULT_MAX_WINDOW_VALUES, env)


def zonal_value_budget(env: Optional[Mapping[str, str]] = None) -> int:
    """Return the zonal value budget from ``GEO_RASTER_MAX_ZONAL_VALUES``.

    Unset or blank means :data:`DEFAULT_MAX_ZONAL_VALUES`; anything that is not
    a positive integer raises :class:`ValidationError` naming the variable.
    """
    return _env_budget(MAX_ZONAL_VALUES_ENV, DEFAULT_MAX_ZONAL_VALUES, env)


def _env_budget(name: str, default: int, env: Optional[Mapping[str, str]]) -> int:
    raw = ((env if env is not None else os.environ).get(name) or "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ValidationError(
            f"{name} must be a positive integer (a number of values), got {raw!r}",
            source=_SOURCE,
            detail={"parameter": name},
        ) from None
    if value <= 0:
        raise ValidationError(
            f"{name} must be a positive integer, got {value}",
            source=_SOURCE,
            detail={"parameter": name},
        )
    return value


def _resolve_budget(max_values: Optional[int]) -> int:
    if max_values is None:
        return window_value_budget()
    return _check_max_values(max_values)


def _resolve_zonal_budget(max_values: Optional[int]) -> int:
    if max_values is None:
        return zonal_value_budget()
    return _check_max_values(max_values)


def _check_max_values(max_values: object) -> int:
    if isinstance(max_values, bool) or not isinstance(max_values, int) or max_values <= 0:
        raise ValidationError(
            "max_values must be a positive integer",
            source=_SOURCE,
            detail={"parameter": "max_values"},
        )
    return max_values


def _check_budget(
    pixel: PixelWindow,
    n_bands: int,
    budget: int,
    *,
    tool: str,
    source_id: str,
) -> None:
    """Raise unless ``pixel`` x ``n_bands`` values fit in ``budget``."""
    values = pixel.width * pixel.height * n_bands
    if values <= budget:
        return
    if tool == "band_math":
        shape = f"{pixel.width} x {pixel.height} pixels x 1 output band"
    else:
        noun = "band" if n_bands == 1 else "bands"
        shape = f"{pixel.width} x {pixel.height} pixels x {n_bands} {noun}"
    raise ValidationError(
        f"window is {shape} = {values:,} values, over the limit of {budget:,} "
        f"({MAX_WINDOW_VALUES_ENV}). For statistics over an area, use "
        "zonal_statistics or zonal_band_math. To look at pixels, request a "
        "smaller window.",
        source=source_id,
        detail={
            "parameter": "window",
            "values": values,
            "max_values": budget,
            "width": pixel.width,
            "height": pixel.height,
            "bands": n_bands,
        },
    )


def _byte_source(
    href: str,
    *,
    http: Optional[HttpClient],
    region: str,
    reader: Optional[ByteRangeReader],
) -> Tuple[ByteRangeReader, Optional[HttpClient]]:
    """Return ``(byte_range_reader, client_to_close_or_None)`` for ``href``."""
    if reader is not None:
        return reader, None
    client = http if http is not None else HttpClient()
    source = HttpRangeReader(href, client, region=region, source_id=href)
    return source, (client if http is None else None)


async def _read_checked(
    *,
    href: str,
    window: Union[PixelWindow, GeoWindow],
    select_bands: Callable[[CogMetadata], List[int]],
    output_bands: Optional[int],
    budget: int,
    tool: str,
    http: Optional[HttpClient],
    region: str,
    reader: Optional[ByteRangeReader],
) -> Tuple[CogMetadata, PixelWindow, List[int], List[List[float]]]:
    """Open, pick bands, resolve the window, check the budget, then read tiles.

    ``output_bands`` is the band count the budget charges; ``None`` charges
    every band read. Only metadata reads happen before the budget check.
    """
    source, close_client = _byte_source(href, http=http, region=region, reader=reader)
    try:
        cog = CogReader(source, source_id=href)
        meta = await cog.open()
        band_indices = select_bands(meta)
        pixel = resolve_pixel_window(window, meta, source_id=href)
        _check_budget(
            pixel,
            len(band_indices) if output_bands is None else output_bands,
            budget,
            tool=tool,
            source_id=href,
        )
        data = await cog.read_window_pixels(
            col_off=pixel.col_off,
            row_off=pixel.row_off,
            width=pixel.width,
            height=pixel.height,
            bands=band_indices,
        )
    finally:
        if close_client is not None:
            await close_client.aclose()
    return meta, pixel, band_indices, data


# ---------------------------------------------------------------------------
# Window resolution
# ---------------------------------------------------------------------------


def resolve_pixel_window(
    window: Union[PixelWindow, GeoWindow],
    meta: CogMetadata,
    *,
    source_id: str,
) -> PixelWindow:
    """Resolve any window to a clamped, in-bounds :class:`PixelWindow`.

    A :class:`PixelWindow` is validated against the asset extent; a
    :class:`GeoWindow` is mapped to pixel space via the asset's geotransform,
    after transforming its box from ``window.crs`` to the file's CRS when a
    ``crs`` is given. Raises :class:`ValidationError` when the window is out of
    bounds, when the asset lacks georeferencing for a GeoWindow, or when the
    resolved window is empty (Requirement 7.12). An empty window whose box
    looks like longitude/latitude on a projected file, with no ``crs``, gets an
    error naming the file's CRS and the fix.
    """
    if isinstance(window, PixelWindow):
        if window.col_off >= meta.width or window.row_off >= meta.height:
            raise ValidationError(
                "window origin lies outside the asset extent "
                f"({meta.width}x{meta.height})",
                source=source_id,
                detail={"parameter": "window"},
            )
        width = min(window.width, meta.width - window.col_off)
        height = min(window.height, meta.height - window.row_off)
        return PixelWindow(
            col_off=window.col_off, row_off=window.row_off, width=width, height=height
        )

    # GeoWindow -> pixel window via the geotransform.
    if meta.geotransform is None:
        raise ValidationError(
            "asset has no georeferencing; supply a pixel window instead",
            source=source_id,
            detail={"parameter": "window"},
        )
    bbox = window.bbox
    if window.crs is not None:
        bbox = bbox_to_file_crs(bbox, window.crs, meta, parameter="window")
    min_x, min_y, max_x, max_y = bbox
    gt = meta.geotransform
    corners = [
        _world_to_pixel(min_x, min_y, gt),
        _world_to_pixel(min_x, max_y, gt),
        _world_to_pixel(max_x, min_y, gt),
        _world_to_pixel(max_x, max_y, gt),
    ]
    cols = [c for c, _ in corners]
    rows = [r for _, r in corners]
    col_start = max(0, int(math.floor(min(cols))))
    col_end = min(meta.width, int(math.ceil(max(cols))))
    row_start = max(0, int(math.floor(min(rows))))
    row_end = min(meta.height, int(math.ceil(max(rows))))
    if col_end <= col_start or row_end <= row_start:
        if window.crs is None and looks_lonlat_bbox(window.bbox) and is_projected(meta):
            raise ValidationError(
                lonlat_window_message(window.bbox, meta),
                source=source_id,
                detail={"parameter": "window", "asset_crs": meta.crs},
            )
        message = "geo window does not overlap the asset extent"
        if window.crs is not None:
            message += (
                f" (the box transformed from {window.crs.strip()} to {meta.crs} is "
                f"{[round(v, 2) for v in bbox]})"
            )
        raise ValidationError(
            message,
            source=source_id,
            detail={"parameter": "window"},
        )
    return PixelWindow(
        col_off=col_start,
        row_off=row_start,
        width=col_end - col_start,
        height=row_end - row_start,
    )


def _world_to_pixel(
    x: float, y: float, gt: Tuple[float, float, float, float, float, float]
) -> Tuple[float, float]:
    """Invert a GDAL-style geotransform to fractional (col, row)."""
    origin_x, px_w, row_rot, origin_y, col_rot, px_h = gt
    det = px_w * px_h - row_rot * col_rot
    if det == 0:
        raise ValidationError("asset geotransform is not invertible")
    dx = x - origin_x
    dy = y - origin_y
    col = (px_h * dx - row_rot * dy) / det
    row = (-col_rot * dx + px_w * dy) / det
    return col, row


# ---------------------------------------------------------------------------
# Parameter validation
# ---------------------------------------------------------------------------


def _validate_href(asset_href: object, *, parameter: str = "asset_href") -> str:
    if not isinstance(asset_href, str) or not asset_href.strip():
        raise ValidationError(
            f"{parameter} must be a non-empty string",
            detail={"parameter": parameter},
        )
    href = asset_href.strip()
    parts = urlsplit(href)
    scheme = parts.scheme.lower()
    if scheme not in ("s3", "http", "https"):
        raise ValidationError(
            f"{parameter} must be an s3:// or http(s):// URL",
            detail={"parameter": parameter},
        )
    if scheme == "s3" and (not parts.netloc or not parts.path.lstrip("/")):
        raise ValidationError(
            f"s3 {parameter} must be of the form s3://<bucket>/<key>",
            detail={"parameter": parameter},
        )
    return href


def _coerce_window(window: WindowArg) -> Union[PixelWindow, GeoWindow]:
    """Validate ``window`` into a model; a GeoWindow's ``crs`` is parsed too.

    Parsing the ``crs`` here means an unknown CRS is rejected before any read.
    """
    if isinstance(window, (PixelWindow, GeoWindow)):
        model = window
    elif isinstance(window, dict):
        try:
            if "bbox" in window:
                model = GeoWindow(**window)
            else:
                model = PixelWindow(**window)
        except PydanticValidationError as exc:
            raise ValidationError(
                f"invalid window: {exc.errors()[0].get('msg', 'malformed window')}",
                detail={"parameter": "window"},
            ) from exc
    else:
        raise ValidationError(
            "window must be a PixelWindow, GeoWindow, or equivalent mapping",
            detail={"parameter": "window"},
        )
    if isinstance(model, GeoWindow) and model.crs is not None:
        parse_crs(model.crs, parameter="window")
    return model


def _validate_bands(
    bands: Optional[Sequence[int]],
    meta: CogMetadata,
    *,
    source_id: str,
) -> List[int]:
    if bands is None:
        return list(range(1, meta.samples_per_pixel + 1))
    band_list = list(bands)
    if not band_list:
        raise ValidationError(
            "bands must be a non-empty list of 1-based band indices",
            source=source_id,
            detail={"parameter": "bands"},
        )
    for b in band_list:
        if isinstance(b, bool) or not isinstance(b, int):
            raise ValidationError(
                "band indices must be integers",
                source=source_id,
                detail={"parameter": "bands"},
            )
        if b < 1 or b > meta.samples_per_pixel:
            raise ValidationError(
                f"band {b} is out of range; asset has {meta.samples_per_pixel} "
                "band(s) (1-based)",
                source=source_id,
                detail={"parameter": "bands"},
            )
    return band_list


def _check_expression_bands(node: ast.AST, meta: CogMetadata, *, source_id: str) -> None:
    """Reject a ``B<n>`` past the file's band count, pointing to ``assets``.

    The message uses the tokens as the caller wrote them, because the usual
    cause is a one-band-per-file catalog (Sentinel-2 on Earth Search), where
    ``B04`` is not band 4 of the ``B08`` file but a file of its own.
    """
    written: Dict[str, int] = {}
    for name in ast.walk(node):
        if isinstance(name, ast.Name):
            match = _BAND_TOKEN.match(name.id)
            if match:
                written.setdefault(name.id, int(match.group(1)))
    over = sorted(
        ((band, ident) for ident, band in written.items() if band > meta.samples_per_pixel)
    )
    if not over:
        return
    band, ident = over[0]
    count = meta.samples_per_pixel
    noun = "band" if count == 1 else "bands"
    tokens = sorted(written, key=lambda t: (-written[t], t))
    example = ", ".join(f'"{t}": "<{t} href>"' for t in tokens)
    raise ValidationError(
        f"{ident} refers to band {band} of this file, which has {count} {noun}. "
        "For one-band-per-file assets such as Sentinel-2 on Earth Search, pass "
        f"assets={{{example}}} instead of asset_href, or use zonal_band_math for "
        "statistics over an area.",
        source=source_id,
        detail={"parameter": "expression"},
    )


# ---------------------------------------------------------------------------
# Band-math expression parsing + evaluation (safe AST subset)
# ---------------------------------------------------------------------------

_ALLOWED_FUNCS = {
    "abs": abs,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
}


def _normalize_token(text: str) -> Optional[str]:
    """Normalize a band token: ``B08`` -> ``B8``, ``B8A`` stays ``B8A``.

    Returns ``None`` when ``text`` is not ``B<digits>`` plus at most one
    uppercase letter. The band number is not range-checked here.
    """
    match = _TOKEN_RE.match(text)
    if not match:
        return None
    return f"B{int(match.group(1))}{match.group(2)}"


def _token_sort_key(token: str) -> Tuple[int, str]:
    """Order normalized tokens by band number, then suffix (B4, B8, B8A, B11)."""
    match = _TOKEN_RE.match(token)
    if not match:  # pragma: no cover - callers pass normalized tokens
        return (0, token)
    return (int(match.group(1)), match.group(2))


def _parse_expression(expression: object, *, source_id: str) -> Tuple[ast.AST, List[int]]:
    """Parse a single-file band-math expression into an AST and its band numbers.

    Only a safe arithmetic subset is allowed: numeric literals, ``B<n>`` band
    references, ``+ - * /``, parentheses, unary +/-, and the whitelisted
    functions ``abs``/``min``/``max``/``sqrt``. Anything else raises a
    :class:`ValidationError` (Requirement 7.12). A letter-suffixed token such as
    ``B8A`` names a separate file, so it is rejected with a pointer to
    ``assets``.
    """
    referenced: set[int] = set()

    def on_name(name: str) -> None:
        match = _BAND_TOKEN.match(name)
        if match:
            band = int(match.group(1))
            if band < 1:
                raise ValidationError(
                    "band references must be 1-based (e.g. B1)",
                    source=source_id,
                    detail={"parameter": "expression"},
                )
            referenced.add(band)
            return
        if _TOKEN_RE.match(name):
            raise ValidationError(
                f"{name} names a separate file, not a band of this file; pass "
                f'assets={{"{name}": "<href>", ...}} instead of asset_href',
                source=source_id,
                detail={"parameter": "expression"},
            )
        raise ValidationError(
            f"unknown identifier {name!r}; reference bands as B<n>",
            source=source_id,
            detail={"parameter": "expression"},
        )

    body = _parse_tree(expression, on_name, source_id=source_id)
    if not referenced:
        raise ValidationError(
            "expression must reference at least one band (e.g. B4, B5)",
            source=source_id,
            detail={"parameter": "expression"},
        )
    return body, sorted(referenced)


def _parse_expression_tokens(
    expression: object, *, source_id: str
) -> Tuple[ast.AST, List[str]]:
    """Parse a multi-file expression into an AST and its normalized tokens.

    Same safe subset as :func:`_parse_expression`, but identifiers are tokens
    bound to separate files: ``B<n>`` or ``B<n><letter>`` (``B08`` and ``B8``
    both normalize to ``B8``; ``B8A`` stays ``B8A``). Tokens are returned in
    band order (B4, B8, B8A, B11).
    """
    referenced: set[str] = set()

    def on_name(name: str) -> None:
        token = _normalize_token(name)
        if token is None:
            raise ValidationError(
                f"unknown identifier {name!r}; reference bands as B<n> or "
                "B<n><letter> (e.g. B08, B8A)",
                source=source_id,
                detail={"parameter": "expression"},
            )
        if _token_sort_key(token)[0] < 1:
            raise ValidationError(
                "band references must be 1-based (e.g. B1)",
                source=source_id,
                detail={"parameter": "expression"},
            )
        referenced.add(token)

    body = _parse_tree(expression, on_name, source_id=source_id)
    if not referenced:
        raise ValidationError(
            "expression must reference at least one band (e.g. B04, B08)",
            source=source_id,
            detail={"parameter": "expression"},
        )
    return body, sorted(referenced, key=_token_sort_key)


def _parse_tree(
    expression: object, on_name: Callable[[str], None], *, source_id: str
) -> ast.AST:
    if not isinstance(expression, str) or not expression.strip():
        raise ValidationError(
            "expression must be a non-empty string",
            source=source_id,
            detail={"parameter": "expression"},
        )
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValidationError(
            f"expression is not valid: {exc.msg}",
            source=source_id,
            detail={"parameter": "expression"},
        ) from exc
    _check_node(tree.body, on_name, source_id=source_id)
    return tree.body


def _check_node(
    node: ast.AST, on_name: Callable[[str], None], *, source_id: str
) -> None:
    if isinstance(node, ast.BinOp):
        if not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            _reject(type(node.op).__name__, source_id)
        _check_node(node.left, on_name, source_id=source_id)
        _check_node(node.right, on_name, source_id=source_id)
    elif isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, (ast.UAdd, ast.USub)):
            _reject(type(node.op).__name__, source_id)
        _check_node(node.operand, on_name, source_id=source_id)
    elif isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_FUNCS:
            _reject("function call", source_id)
        if node.keywords:
            _reject("keyword arguments", source_id)
        for arg in node.args:
            _check_node(arg, on_name, source_id=source_id)
    elif isinstance(node, ast.Name):
        on_name(node.id)
    elif isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            _reject("non-numeric constant", source_id)
    else:
        _reject(type(node).__name__, source_id)


def _reject(what: str, source_id: str) -> None:
    raise ValidationError(
        f"unsupported expression element: {what}",
        source=source_id,
        detail={"parameter": "expression"},
    )


def _eval_node(node: ast.AST, env: Dict[str, float]) -> float:
    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left, env)
        right = _eval_node(node.right, env)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right  # ZeroDivisionError handled by caller
    if isinstance(node, ast.UnaryOp):
        operand = _eval_node(node.operand, env)
        return +operand if isinstance(node.op, ast.UAdd) else -operand
    if isinstance(node, ast.Call):
        func = _ALLOWED_FUNCS[node.func.id]  # type: ignore[attr-defined]
        return float(func(*[_eval_node(a, env) for a in node.args]))
    if isinstance(node, ast.Name):
        return env[node.id]
    if isinstance(node, ast.Constant):
        return float(node.value)
    raise ValueError("unevaluable expression node")  # pragma: no cover - guarded by parse
