"""Per-pixel multi-asset band math: zonal statistics and per-pixel windows.

This module closes the gap that single-file band math cannot: on catalogs such
as Earth Search, the bands an index needs (e.g. NDVI's NIR ``B08`` and Red
``B04``) live in **separate single-band Cloud-Optimized GeoTIFFs**, so a single
``asset_href`` can never reference both. Each token in an expression (``B<n>``,
or ``B<n><letter>`` such as Sentinel-2's ``B8A``) is bound to its own asset
href, each band's window is read directly from S3/HTTP byte ranges, and the
expression is evaluated **per pixel** to build a true derived-index grid (NDVI,
NDWI, NBR, ...). Two capabilities share that machinery:

* :func:`zonal_band_math` reduces the grid, over the union of the zones, to
  per-zone statistics via the pure
  :func:`geo_raster.zonal.compute_zonal_statistics`.
* :func:`band_math_assets` returns the grid over a window as a
  :class:`~geo_raster.window_models.RasterArray`; it backs
  :func:`geo_raster.window_reader.band_math` when ``assets`` is given.

The zonal result is a genuine per-pixel index distribution summarized per zone
(``min``/``max``/``mean``/``sum``/``count``) — not a ratio-of-means
approximation — obtained in a single MCP call with no external raster toolchain.

Correctness contract:

* The referenced band assets must share the same pixel grid over the read window
  (identical resolved size and geotransform). For Sentinel-2 this holds within
  one resolution: the 10 m bands (B02/B03/B04/B08) or the 20 m bands
  (B05/B06/B07/B8A/B11/B12). Mixing resolutions (e.g. a 10 m band with a 20 m
  band) is rejected with a :class:`~geo_common.errors.ValidationError` that
  names the same-resolution workaround, rather than silently misaligned
  (Requirement 7.12 validation surface). geo-raster does not resample.
* Zones (and window boxes) are in the assets' CRS unless ``crs`` (or the
  window's ``crs``) names theirs; then they are transformed to it.
* nodata / divide-by-zero propagate to a masked (NaN) pixel that is excluded
  from every zone's statistics.
"""

from __future__ import annotations

import ast
import math
import re
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from geo_common.cog import window_geotransform
from geo_common.errors import ValidationError
from geo_common.http import HttpClient

from geo_raster.cog import ByteRangeReader, CogMetadata, CogReader, HttpRangeReader
from geo_raster.crs_support import parse_crs, zones_to_file_crs
from geo_raster.models import FeatureCollection, RasterGrid, ZoneStat
from geo_raster.reader import DEFAULT_S3_REGION, read_raster_grid
from geo_raster.window_models import PixelWindow, RasterArray
from geo_raster.window_reader import (
    MAX_ZONAL_VALUES_ENV,
    WindowArg,
    _check_budget,
    _coerce_window,
    _eval_node,
    _normalize_token,
    _parse_expression_tokens,
    _resolve_budget,
    _resolve_zonal_budget,
    _token_sort_key,
    _validate_href,
    resolve_pixel_window,
)
from geo_raster.zonal import (
    _hint_lonlat_zones,
    _open_metadata,
    _validate_stats,
    _zones_bbox,
    compute_zonal_statistics,
)

__all__ = ["zonal_band_math", "band_math_assets"]

_SOURCE = "geo-raster"
_BAND_TOKEN = re.compile(r"^B(\d+)$")
#: Geotransform elements are compared with this absolute tolerance when checking
#: that two band assets share the same pixel grid over the read window.
_GT_TOL = 1e-6

#: The same-resolution workaround named by every grid-mismatch error.
_SAME_GRID_ADVICE = (
    "geo-raster does not resample: bind bands of one resolution. For Sentinel-2, "
    "use the 20 m bands, for example B8A with B11 or B12, instead of the 10 m B08."
)


def _normalize_assets(assets: object) -> Dict[str, str]:
    """Map an ``assets`` argument to ``{token: href}`` (Requirement 7.12).

    Accepts keys as band tokens (``"B08"``, ``"B8"``, ``"B8A"``), bare numbers
    (``"8"``, ``8``), and href values as non-empty strings. Leading zeros are
    normalized (``"B08"`` and ``"B8"`` both mean ``B8``), so a token cannot be
    declared twice under different spellings.
    """
    if not isinstance(assets, Mapping) or not assets:
        raise ValidationError(
            "assets must be a non-empty mapping of band token -> asset href "
            "(e.g. {\"B08\": \"s3://.../B08.tif\", \"B04\": \"s3://.../B04.tif\"})",
            source=_SOURCE,
            detail={"parameter": "assets"},
        )
    out: Dict[str, str] = {}
    for raw_key, raw_href in assets.items():
        token = _coerce_band_key(raw_key)
        if not isinstance(raw_href, str) or not raw_href.strip():
            raise ValidationError(
                f"asset href for band token {raw_key!r} must be a non-empty string",
                source=_SOURCE,
                detail={"parameter": "assets"},
            )
        if token in out:
            raise ValidationError(
                f"band {token} is declared more than once in assets "
                "(check for duplicate B<n>/B0<n> spellings)",
                source=_SOURCE,
                detail={"parameter": "assets"},
            )
        out[token] = raw_href.strip()
    return out


def _coerce_band_key(key: object) -> str:
    """Coerce an ``assets`` (or ``readers``) key to a normalized token.

    ``8``, ``"8"``, ``"B08"`` and ``"B8"`` all become ``"B8"``; ``"B8A"`` stays
    ``"B8A"`` (Requirement 7.12).
    """
    if isinstance(key, bool):  # bool is an int subclass; reject explicitly.
        raise ValidationError(
            "assets band token must be a B<n> string or a band number, not a bool",
            source=_SOURCE,
            detail={"parameter": "assets"},
        )
    if isinstance(key, int):
        token: Optional[str] = f"B{key}"
    elif isinstance(key, str):
        text = key.strip()
        token = _normalize_token(text)
        if token is None and text.isdigit():
            token = f"B{int(text)}"
    else:
        token = None
    if token is None:
        raise ValidationError(
            f"invalid assets band token {key!r}; use B<n> or B<n><letter> (e.g. "
            "B08, B8A) or a band number",
            source=_SOURCE,
            detail={"parameter": "assets"},
        )
    if _token_sort_key(token)[0] < 1:
        raise ValidationError(
            "assets band tokens must be 1-based (e.g. B1)",
            source=_SOURCE,
            detail={"parameter": "assets"},
        )
    return token


def _label(key: Union[int, str]) -> str:
    return f"B{key}" if isinstance(key, int) else str(key)


def _grid_mismatch(
    token: Union[int, str],
    reference_token: Union[int, str],
    *,
    size: Optional[Tuple[int, int]] = None,
    reference_size: Optional[Tuple[int, int]] = None,
) -> ValidationError:
    """The error for band assets that are not on one pixel grid."""
    if size is not None and reference_size is not None:
        what = (
            "band assets are not on the same pixel grid over the read window "
            f"({_label(token)} resolved to {size[0]}x{size[1]}, expected "
            f"{reference_size[0]}x{reference_size[1]} like {_label(reference_token)})."
        )
    else:
        what = (
            f"band assets are not on the same pixel grid over the read window "
            f"({_label(token)} does not align with {_label(reference_token)}'s "
            "geotransform: the origin or resolution differs)."
        )
    return ValidationError(
        f"{what} {_SAME_GRID_ADVICE}",
        source=_SOURCE,
        detail={"parameter": "assets"},
    )


def _assert_aligned(
    reference: RasterGrid,
    other: RasterGrid,
    token: Union[int, str],
    reference_token: Union[int, str],
) -> None:
    """Raise unless ``other`` shares ``reference``'s window grid (Req 7.12)."""
    if (other.width, other.height) != (reference.width, reference.height):
        raise _grid_mismatch(
            token,
            reference_token,
            size=(other.width, other.height),
            reference_size=(reference.width, reference.height),
        )
    if not _same_geotransform(reference.geotransform, other.geotransform):
        raise _grid_mismatch(token, reference_token)


def _same_geotransform(a: Sequence[float], b: Sequence[float]) -> bool:
    return all(math.isclose(x, y, abs_tol=_GT_TOL, rel_tol=0.0) for x, y in zip(a, b))


def _check_missing(referenced: Sequence[str], assets_by_token: Mapping[str, str]) -> None:
    missing = [t for t in referenced if t not in assets_by_token]
    if missing:
        have = ", ".join(sorted(assets_by_token, key=_token_sort_key))
        raise ValidationError(
            f"expression references band(s) {', '.join(missing)} with no matching "
            f"asset; assets provides: {have}",
            source=_SOURCE,
            detail={"parameter": "assets"},
        )


def _normalize_readers(
    readers: Optional[Mapping[object, ByteRangeReader]],
) -> Dict[str, ByteRangeReader]:
    if not readers:
        return {}
    return {_coerce_band_key(key): reader for key, reader in readers.items()}


async def zonal_band_math(
    *,
    assets: Dict[str, str],
    expression: str,
    zones: FeatureCollection,
    stats: Optional[Sequence[str]] = None,
    http: Optional[HttpClient] = None,
    region: str = DEFAULT_S3_REGION,
    readers: Optional[Mapping[object, ByteRangeReader]] = None,
    crs: Optional[str] = None,
    max_values: Optional[int] = None,
) -> List[ZoneStat]:
    """Compute a per-pixel band-math index across assets, summarized per zone.

    Parameters
    ----------
    assets:
        Mapping of band token to asset href, e.g.
        ``{"B08": ".../B08.tif", "B04": ".../B04.tif"}``. Tokens are ``B<n>``
        or ``B<n><letter>`` (``B8A``). Each token the ``expression`` references
        must have a matching entry; the first band of each asset is read.
    expression:
        Band-math expression referencing the tokens, e.g. NDVI is
        ``"(B08 - B04) / (B08 + B04)"``. Only the safe arithmetic subset shared
        with :func:`geo_raster.window_reader.band_math` is allowed.
    zones:
        GeoJSON vector zones to summarize the index over, in the assets' CRS
        unless ``crs`` is given.
    stats:
        Subset of ``min``/``max``/``mean``/``sum``/``count`` (default: all).
    http / region / readers:
        Shared client / S3 region / optional per-band pre-built byte-range
        readers (used by tests with in-memory assets; keyed by token or band
        number).
    crs:
        CRS of the zone coordinates (e.g. ``"EPSG:4326"``); the zones are
        transformed to the assets' CRS. ``None`` means they already are in it.
    max_values:
        Cap on the union window of the zones (width x height pixels) read from
        each asset. ``None`` resolves ``GEO_RASTER_MAX_ZONAL_VALUES`` or the
        default of 16,777,216.

    Returns
    -------
    list[ZoneStat]
        Per-zone statistics over the true per-pixel index. Zones with no
        overlapping cells get a no-data indication (Requirement 8.8), with a
        ``hint`` when lon/lat zones were passed to projected assets without
        ``crs``.

    Raises
    ------
    ValidationError
        For malformed ``assets``/``expression``/``stats``/zones/``crs``, a
        referenced band with no asset, band assets that do not share a
        common pixel grid over the read window (Requirement 7.12), or a union
        window over ``max_values`` (raised before any tile is read).
    """
    requested = _validate_stats(stats, source=_SOURCE)
    assets_by_token = _normalize_assets(assets)
    node, referenced = _parse_expression_tokens(expression, source_id=_SOURCE)
    _check_missing(referenced, assets_by_token)
    budget = _resolve_zonal_budget(max_values)
    if crs is not None:
        parse_crs(crs, parameter="crs")

    if not zones.features:
        # No zones -> nothing to summarize; no read is issued.
        return []

    window_bbox = _zones_bbox(zones, source=_SOURCE)
    readers_by_token = _normalize_readers(readers)

    owns_client = http is None and any(t not in readers_by_token for t in referenced)
    client = HttpClient() if owns_client else http
    try:
        first = referenced[0]

        async def open_meta() -> CogMetadata:
            return await _open_metadata(
                assets_by_token[first],
                http=client,
                region=region,
                reader=readers_by_token.get(first),
            )

        if crs is not None:
            zones = zones_to_file_crs(zones, crs, await open_meta(), parameter="crs")
            window_bbox = _zones_bbox(zones, source=_SOURCE)

        grids: Dict[str, RasterGrid] = {}
        for token in referenced:
            reader_t = readers_by_token.get(token)
            grids[token] = await read_raster_grid(
                raster_href=assets_by_token[token],
                window_bbox=window_bbox,
                band=1,
                http=client if reader_t is None else None,
                region=region,
                reader=reader_t,
                max_values=budget,
                budget_name=MAX_ZONAL_VALUES_ENV,
            )

        index_grid = _evaluate_index(grids, referenced, node, key_of=_normalize_token)
        results = compute_zonal_statistics(index_grid, zones, requested, source=_SOURCE)
        if crs is None:
            results = await _hint_lonlat_zones(results, zones, open_meta)
    finally:
        if owns_client and client is not None:
            await client.aclose()
    return results


async def band_math_assets(
    *,
    assets: Mapping[object, str],
    expression: str,
    window: WindowArg,
    http: Optional[HttpClient] = None,
    region: str = DEFAULT_S3_REGION,
    readers: Optional[Mapping[object, ByteRangeReader]] = None,
    max_values: Optional[int] = None,
) -> RasterArray:
    """Per-pixel band math over a window, one single-band file per token.

    Backs :func:`geo_raster.window_reader.band_math` when ``assets`` is given.
    Every check runs before any tile is read: the inputs, then each asset's
    header, the window resolved on each asset (applying ``window.crs``), the
    shared pixel grid, and the value budget (width x height). The result is one
    float64 band; masked pixels (nodata or NaN inputs, a zero denominator) are
    NaN.
    """
    win_model = _coerce_window(window)
    assets_by_token = _normalize_assets(assets)
    node, referenced = _parse_expression_tokens(expression, source_id=_SOURCE)
    _check_missing(referenced, assets_by_token)
    hrefs = {t: _validate_href(assets_by_token[t], parameter="assets") for t in referenced}
    budget = _resolve_budget(max_values)
    readers_by_token = _normalize_readers(readers)

    owns_client = http is None and any(t not in readers_by_token for t in referenced)
    client = HttpClient() if owns_client else http
    try:
        cogs: Dict[str, CogReader] = {}
        metas: Dict[str, CogMetadata] = {}
        pixels: Dict[str, PixelWindow] = {}
        for token in referenced:
            source = readers_by_token.get(token)
            if source is None:
                source = HttpRangeReader(
                    hrefs[token], client, region=region, source_id=hrefs[token]
                )
            cogs[token] = CogReader(source, source_id=hrefs[token])
            metas[token] = await cogs[token].open()
            pixels[token] = resolve_pixel_window(
                win_model, metas[token], source_id=hrefs[token]
            )

        first = referenced[0]
        ref_pixel = pixels[first]
        ref_gt = window_geotransform(metas[first], ref_pixel.col_off, ref_pixel.row_off)
        for token in referenced[1:]:
            pixel = pixels[token]
            if (pixel.width, pixel.height) != (ref_pixel.width, ref_pixel.height):
                raise _grid_mismatch(
                    token,
                    first,
                    size=(pixel.width, pixel.height),
                    reference_size=(ref_pixel.width, ref_pixel.height),
                )
            gt = window_geotransform(metas[token], pixel.col_off, pixel.row_off)
            if not _same_geotransform(ref_gt, gt):
                raise _grid_mismatch(token, first)

        _check_budget(ref_pixel, 1, budget, tool="band_math", source_id=_SOURCE)

        grids: Dict[str, RasterGrid] = {}
        for token in referenced:
            pixel, meta = pixels[token], metas[token]
            data = await cogs[token].read_window_pixels(
                col_off=pixel.col_off,
                row_off=pixel.row_off,
                width=pixel.width,
                height=pixel.height,
                bands=[1],
            )
            grids[token] = RasterGrid(
                width=pixel.width,
                height=pixel.height,
                geotransform=window_geotransform(meta, pixel.col_off, pixel.row_off),
                nodata=meta.nodata,
                dtype=meta.dtype,
                values=data[0],
            )
    finally:
        if owns_client and client is not None:
            await client.aclose()

    index_grid = _evaluate_index(grids, referenced, node, key_of=_normalize_token)
    return RasterArray(
        width=index_grid.width,
        height=index_grid.height,
        band_indices=[0],
        dtype="float64",
        nodata=None,
        data=[index_grid.values],
    )


def _band_number(name: str) -> Optional[int]:
    """Default identifier -> grid key mapping: ``B<digits>`` -> band number."""
    match = _BAND_TOKEN.match(name)
    return int(match.group(1)) if match else None


def _evaluate_index(
    grids: Mapping[Union[int, str], RasterGrid],
    referenced: Sequence[Union[int, str]],
    node,
    *,
    key_of: Callable[[str], Optional[Union[int, str]]] = _band_number,
) -> RasterGrid:
    """Evaluate the parsed expression per pixel across aligned band grids.

    ``key_of`` maps an expression identifier to its key in ``grids``: by
    default ``B<digits>`` to the band number; the token tools pass
    :func:`~geo_raster.window_reader._normalize_token`. Produces a single-band
    float :class:`RasterGrid`. A pixel is masked (NaN, excluded from every
    zone's statistics) when any contributing band is nodata or NaN, or when
    evaluation hits a zero denominator / domain error.
    """
    reference = grids[referenced[0]]
    for key in referenced[1:]:
        _assert_aligned(reference, grids[key], key, referenced[0])

    width, height = reference.width, reference.height
    if width == 0 or height == 0:
        # Window does not overlap the assets: empty grid -> all zones no-data.
        return RasterGrid(
            width=0,
            height=0,
            geotransform=reference.geotransform,
            nodata=None,
            dtype="float64",
            values=[],
        )

    band_values = {k: grids[k].values for k in referenced}
    band_nodata = {k: grids[k].nodata for k in referenced}
    # Map each literal identifier in the expression (e.g. "B08", "B8") to its
    # grid key, so the evaluator can look up env by the exact node.id and
    # both zero-padded and unpadded spellings resolve correctly.
    id_to_key: Dict[str, Union[int, str]] = {}
    for name in {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}:
        key = key_of(name)
        if key is not None:
            id_to_key[name] = key
    out: List[float] = [math.nan] * (width * height)

    for i in range(width * height):
        env: Dict[str, float] = {}
        masked = False
        for ident, k in id_to_key.items():
            v = band_values[k][i]
            nd = band_nodata[k]
            if (nd is not None and v == nd) or v != v:  # nodata or NaN
                masked = True
                break
            env[ident] = v
        if masked:
            continue
        try:
            out[i] = float(_eval_node(node, env))
        except (ZeroDivisionError, ValueError):
            out[i] = math.nan

    return RasterGrid(
        width=width,
        height=height,
        geotransform=reference.geotransform,
        nodata=None,
        dtype="float64",
        values=out,
    )
