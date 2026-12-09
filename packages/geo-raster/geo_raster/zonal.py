"""geo-raster's ``zonal_statistics`` tool: read a raster window, then reduce.

The **pure** reducer (:func:`compute_zonal_statistics` and its helpers) now lives
in :mod:`geo_common.zonal` so other servers can reuse it without depending on
geo-raster. This module keeps the async ``zonal_statistics`` tool wrapper — read
only the tiles overlapping the union of the zones by byte range, then reduce —
and re-exports the pure reducer names so existing
``from geo_raster.zonal import ...`` imports keep working.

Zones are in the raster's CRS unless ``crs`` names theirs; then they are
transformed to the raster's CRS first (:mod:`geo_raster.crs_support`). Without
``crs``, a result where every zone is ``no_data`` because lon/lat zones were
passed to a projected raster carries a ``hint`` saying so.
"""

from __future__ import annotations

from typing import Awaitable, Callable, List, Optional, Sequence

from geo_common.cog import DEFAULT_S3_REGION, ByteRangeReader, CogMetadata, CogReader
from geo_common.cog import HttpRangeReader
from geo_common.http import HttpClient
from geo_common.raster_models import FeatureCollection, ZoneStat
from geo_common.raster_read import _validate_href as _validate_raster_href
from geo_common.zonal import (
    _validate_stats,
    _zones_bbox,
    compute_zonal_statistics,
)

from geo_raster.crs_support import (
    is_projected,
    looks_lonlat_geojson,
    lonlat_zone_hint,
    parse_crs,
    zones_to_file_crs,
)
from geo_raster.reader import read_raster_grid
from geo_raster.window_reader import MAX_ZONAL_VALUES_ENV, _resolve_zonal_budget

__all__ = ["compute_zonal_statistics", "zonal_statistics"]


async def zonal_statistics(
    *,
    raster_href: str,
    zones: FeatureCollection,
    stats: Optional[Sequence[str]] = None,
    band: int = 1,
    http: Optional[HttpClient] = None,
    region: str = DEFAULT_S3_REGION,
    reader: Optional[ByteRangeReader] = None,
    crs: Optional[str] = None,
    max_values: Optional[int] = None,
) -> List[ZoneStat]:
    """Per-zone raster statistics (Requirements 8.7, 8.8, 12.6).

    Validates the requested statistics, reads only the raster window overlapping
    the union of the zones directly from S3 byte ranges, and computes each
    zone's ``min``/``max``/``mean``/``sum``/``count``/``std`` (population standard
    deviation) over the cells whose center falls inside it. Zones with no
    overlapping cells receive a no-data indication while the others still
    receive statistics (Requirement 8.8). On an S3 read failure after the shared
    client's retry attempts within the 30-second window, the operation aborts
    with local storage unchanged and a ``network`` Error_Taxonomy error
    indicating the S3 read failure (Requirement 12.6).

    ``crs`` is the CRS of the zone coordinates (e.g. ``"EPSG:4326"``); the zones
    are transformed to the raster's CRS. ``None`` means the zones are already in
    the raster's CRS.

    ``max_values`` caps the union window of the zones (width x height pixels);
    ``None`` resolves ``GEO_RASTER_MAX_ZONAL_VALUES`` or the default of
    16,777,216. A larger window is rejected after the header is read and
    before any tile is fetched.
    """
    requested = _validate_stats(
        stats, source=raster_href if isinstance(raster_href, str) else "geo-raster"
    )
    budget = _resolve_zonal_budget(max_values)
    if crs is not None:
        parse_crs(crs, parameter="crs")

    if not zones.features:
        # No zones -> nothing to summarize; no read is issued.
        return []

    # Validate every zone geometry up front and compute the read window.
    window_bbox = _zones_bbox(zones, source="geo-raster")

    async def open_meta() -> CogMetadata:
        return await _open_metadata(raster_href, http=http, region=region, reader=reader)

    if crs is not None:
        zones = zones_to_file_crs(zones, crs, await open_meta(), parameter="crs")
        window_bbox = _zones_bbox(zones, source="geo-raster")

    grid = await read_raster_grid(
        raster_href=raster_href,
        window_bbox=window_bbox,
        band=band,
        http=http,
        region=region,
        reader=reader,
        max_values=budget,
        budget_name=MAX_ZONAL_VALUES_ENV,
    )
    results = compute_zonal_statistics(grid, zones, requested, source="geo-raster")
    if crs is None:
        results = await _hint_lonlat_zones(results, zones, open_meta)
    return results


async def _open_metadata(
    href: str,
    *,
    http: Optional[HttpClient],
    region: str,
    reader: Optional[ByteRangeReader],
) -> CogMetadata:
    """Read only a raster's header (a few small byte ranges) for its CRS."""
    href = _validate_raster_href(href)
    if reader is not None:
        return await CogReader(reader, source_id=href).open()
    client = http if http is not None else HttpClient()
    try:
        source = HttpRangeReader(href, client, region=region, source_id=href)
        return await CogReader(source, source_id=href).open()
    finally:
        if http is None:
            await client.aclose()


async def _hint_lonlat_zones(
    results: List[ZoneStat],
    zones: FeatureCollection,
    open_meta: Callable[[], Awaitable[CogMetadata]],
) -> List[ZoneStat]:
    """Add a ``hint`` when every zone is no_data because of lon/lat zones.

    Applies only when every result is ``no_data``, every zone vertex looks like
    longitude/latitude, and the raster is projected. Zones in projected
    coordinates that simply miss the raster keep a bare ``no_data``.
    """
    if not results or not all(r.no_data for r in results):
        return results
    if not all(
        f.geometry is not None and looks_lonlat_geojson(f.geometry) for f in zones.features
    ):
        return results
    meta = await open_meta()
    if not is_projected(meta):
        return results
    hint = lonlat_zone_hint(meta)
    return [r.model_copy(update={"hint": hint}) for r in results]
