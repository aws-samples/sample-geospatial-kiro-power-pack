---
name: stac-discover-analyze
description: >-
  Discover, read, and analyze geospatial assets from a STAC catalog:
  stac_search -> select assets -> windowed read_window -> analyze ->
  summarize provenance.
inclusion: fileMatch
fileMatchPattern:
  - "**/*stac*"
  - "**/*discover*"
  - "**/*.ipynb"
---

# Steering Workflow: STAC Discover -> Download -> Analyze

Drive a discover → process → analyze pipeline that finds assets via STAC, reads
only the pixels needed, analyzes them, and reports full provenance.

- Provider tools: `geo-stac.list_collections`, `geo-stac.stac_search`,
  `geo-raster.read_window`,
  `geo-raster.band_math`, plus an analysis tool
  (`geo-foundation-models.embed_tile`, `geo-raster.zonal_statistics`,
  `geo-raster.zonal_band_math`, ...)
- Requirements: 7.1 (STAC search ≤30s, assets + spatio-temporal metadata,
  paged up to `limit`: default 100, cap 1000), 7.2 (windowed read returns only in-window pixels, no full-asset copy),
  7.12 (validation of bbox / time range), 4.4 (provenance by source id),
  4.7 / 4.8 (partial labeling under degradation)
- Related skills: `stac-metadata`, `cloud-optimized-formats`, `tool-selection`

## Prerequisites

- Python 3.10 or higher.
- The `geo-stac` and `geo-raster` servers installed and registered in
  `mcp.json` (e.g. `uvx --from ./packages/geo-stac geo-stac`, `uvx --from ./packages/geo-raster geo-raster`), plus any analysis server
  used (`geo-foundation-models`). These provide `stac_search`, `read_window`,
  `band_math`, and the analysis tool.
- No credentials required for the open Earth Search STAC catalog and public COG
  reads; configure optional keys only for restricted catalogs.
- Familiarity with STAC metadata, bounding boxes, and datetime ranges.

## Activation

Active when the open/edited file matches `**/*stac*`, `**/*discover*`, or a
discovery notebook (`**/*.ipynb`). If steps cannot be presented, deactivate and
report this workflow name plus the reason. Deactivate when the triggering file
no longer matches.

## Steps (in order)

1. **Define the query.** Establish the spatial extent (`bbox`), the temporal
   range (`datetime_range`), and target `collections`. When you don't know a
   catalog's collection ids — or you're targeting Planetary Computer / CMR-STAC,
   which return nothing without a `collections` filter — call
   `geo-stac.list_collections(catalog=..., query="sentinel")` first to discover
   what the catalog offers; the returned ids are exactly what `stac_search`
   accepts. Validate the bbox and that the range start is not later than its
   end; reject malformed parameters with an `Error_Taxonomy` validation error
   before searching (Requirement 7.12).
2. **Search the catalog.** Call
   `geo-stac.stac_search(bbox=..., datetime_range=..., collections=...,
   max_cloud_coverage=..., sortby=..., limit=...)`. The tool pages through the
   catalog (at most 100 items per request) up to `limit` (default 100, at most
   1,000 items). Filter cloud cover in the catalog with `max_cloud_coverage`
   (a percentage, 0-100 inclusive) and order with `sortby` (e.g.
   `"eo:cloud_cover"` for least cloudy first, `"-datetime"` for newest
   first); CQL2 filters aren't supported. A full Earth Search item is about
   21 KB, so for more than a few items pass `summary=true` with `assets=[...]`
   (e.g. `["red", "nir"]`) to get compact items (`id`, `datetime`,
   `cloud_cover`, `bbox`, `mgrs_tile`, `boa_offset_applied`, `hrefs`). Expect
   results within 30s, each item carrying its asset references and
   spatio-temporal metadata (Requirement 7.1). A catalog rejection (HTTP 4xx,
   e.g. a timestamp without a time zone) is an error, not an empty result.
   The result is `{number_matched, returned, truncated, items}`. If
   `truncated` is true, `items` holds only the newest `limit` matches: do not
   count or summarize by period from it. Use `number_matched` for the total,
   or raise `limit` (at most 1,000) or search each period separately.
3. **Select assets.** Filter the returned items to the assets you need (e.g. by
   band, cloud cover, or platform) using their STAC metadata. Record which
   item/asset ids you selected.
4. **Windowed read.** For each selected asset call
   `geo-raster.read_window(asset_href=..., window={"bbox": AOI}, bands=...)` so
   only the pixels inside the area of interest are transferred — never copy
   the full asset to local storage (Requirements 7.2, 12.1). The window `bbox`
   is in the file's CRS (UTM metres for Sentinel-2) unless the window names its
   `crs` (e.g. `{"bbox": [...], "crs": "EPSG:4326"}`), which has the box
   transformed; there is no default CRS, and a lon/lat box without `crs` on a
   projected file is rejected. One response holds at most 262,144 values
   (width × height × bands; set by `GEO_RASTER_MAX_WINDOW_VALUES`), about
   512 × 512 pixels of one band. Apply `geo-raster.band_math` for indices
   (NDVI/NDWI/NBR) when needed: with `asset_href`, `B<n>` is band n of that
   file; for catalogs that store one band per file, such as Earth Search, bind
   each token to its own file with `assets={"B08": <nir href>, "B04": <red
   href>}`. The files must share one pixel grid (there is no resampling, so
   pair 20 m bands such as B8A with B11 or B12). For statistics over an area
   larger than the budget, use `geo-raster.zonal_band_math` (or
   `zonal_statistics`) instead of reading pixels.
5. **Analyze.** Run the analysis step on the windowed data — for example
   `geo-foundation-models.embed_tile` for embeddings or
   `geo-raster.zonal_statistics` for summaries — keeping discover → process →
   analyze ordering. When the analysis reduces a raster over a *discovered* AOI
   or zone geometry (a returned item footprint, a basin, an admin boundary),
   reduce that geometry before feeding it in: `geo-ops.simplify` (shape-
   preserving) → `convex_hull` → bbox, and reproject the *reduced* geometry to
   the raster CRS — don't pass a raw high-vertex perimeter straight through
   (`geometry-complexity`, `zonal-statistics`).
6. **Summarize provenance.** Report every source used in the discover, process,
   and analyze steps by source identifier (Requirement 4.4). If any source
   degraded or timed out, label the result partial and enumerate contributing
   and failed sources with their `Error_Taxonomy` categories
   (Requirements 4.7, 4.8).

## Notes

- Keep STAC metadata intact (datetime, bbox, collections) so downstream steps
  and provenance stay accurate (`stac-metadata` skill).
- Prefer cloud-optimized assets and windowed reads to honor "bring compute to
  the data."
- **Catalog specifics for `stac_search` / `stac_search_multi`** (the roster
  differs in what it serves and what it needs):
  - **Earth Search** (Element 84) and **USGS** (Landsat C2) return matches for a
    bbox + datetime query with **no `collections` filter** — good defaults.
  - **Planetary Computer** and **CMR-STAC** (NASA **LPCLOUD**: HLS, MODIS, …)
    return **nothing without a `collections` filter** — always pass
    `collections` when targeting them (e.g. `["sentinel-2-l2a"]`,
    `["HLSS30_2.0"]`).
  - **Copernicus Data Space** serves Sentinel missions (`sentinel-2-l2a`,
    `sentinel-1-grd`, …) as well as **CLMS land-monitoring + Copernicus
    Contributing Missions** products (burned area, FAPAR/LAI, land cover…).
    Pass a `collections` filter. Its item ids and asset keys differ from Earth
    Search's (`S2B_MSIL2A_…`, `B04_10m`), so prefer Earth Search for the
    Sentinel-2 COG workflows in this pack.
  - **Collection ids differ per catalog**, so one `collections=[...]` in
    `stac_search_multi` only matches the catalogs using those ids (Earth Search
    and Planetary Computer share `sentinel-2-l2a`; USGS uses `landsat-c2l2-sr`).
    A collection-less federated search effectively answers from Earth Search +
    USGS only.
