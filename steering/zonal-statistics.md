---
name: zonal-statistics
description: >-
  Compute zonal statistics for a raster over vector zones: load raster + zones
  -> align CRS -> zonal_statistics -> handle no-data zones -> emit GeoParquet.
inclusion: fileMatch
fileMatchPattern:
  - "**/*zonal*"
  - "**/*stats*"
  - "**/*zonal_stats*"
---

# Steering Workflow: Zonal Statistics over Raster and Vector

Summarize a raster within a set of vector zones, returning a defined statistic
per zone and a no-data indication for zones that do not overlap the raster.

- Provider tools: `geo-raster.zonal_statistics`,
  `geo-raster.zonal_band_math`, `geo-ops.transform_crs`, `geo-ops.simplify`,
  `geo-formats.to_geoparquet`
- Requirements: 8.7 (per-zone min/max/mean/sum/count, plus `std` population
  standard deviation), 8.8 (no-data zones still
  return; other zones unaffected), 8.1 (CRS transform), 12.3 (tabular vector
  output is GeoParquet), Property 14 (statistics equal a reference computation)
- Related skills: `crs-handling`, `cloud-optimized-formats`

## Prerequisites

- Python 3.10 or higher.
- The `geo-raster`, `geo-ops`, and `geo-formats` servers installed and
  registered in `mcp.json` (e.g. `uvx --from ./packages/geo-raster geo-raster`, `uvx --from ./packages/geo-ops geo-ops`,
  `uvx --from ./packages/geo-formats geo-formats`), providing `zonal_statistics`, `transform_crs`, and
  `to_geoparquet`.
- Familiarity with coordinate reference systems and CRS alignment.
- Input data: a raster (GeoTIFF/COG) and vector zones (GeoJSON/GeoParquet) for
  the same area.

## Activation

Active when the open/edited file matches `**/*zonal*`, `**/*stats*`, or
`**/*zonal_stats*` (raster × vector statistics code). If steps cannot be
presented, deactivate and report this workflow name plus the reason. Deactivate
when the triggering file no longer matches.

## Steps (in order)

1. **Load inputs.** Resolve the raster href and the vector zones
   (`FeatureCollection`). Read the raster via S3 byte ranges where possible
   rather than copying the full asset (Requirement 12.1). Confirm the requested
   statistics (default: `min`, `max`, `mean`, `sum`, `count`; `std` is also
   supported as an opt-in population standard deviation).
2. **Align CRS.** Compare the raster CRS and the zones CRS. If they differ,
   either pass the zones' CRS as `crs` (e.g. `crs="EPSG:4326"` for lon/lat
   GeoJSON) to `zonal_statistics`/`zonal_band_math`, which transforms the
   zones to the raster CRS, or reproject the zones yourself with
   `geo-ops.transform_crs(geometry=..., src_crs=zones_crs, dst_crs=raster_crs)`
   before any overlap is computed. Without `crs` the zones must already be in
   the raster CRS; there is no EPSG:4326 default. Never assume the CRSs
   already match.
3. **Reduce zone complexity before you call.** A statistic is only as light as
   the geometry you pass. If a zone perimeter has hundreds/thousands of vertices
   (a detailed watershed, admin boundary, or fire perimeter), the inline
   coordinate payload — not the raster window — is what makes the call slow or
   fail. Shrink it first with `geo-ops.simplify(geometry=...,
   tolerance=..., preserve_topology=True)`, which keeps the concave shape
   (unlike `convex_hull`, a lossy superset); fall back to `convex_hull` or a
   bounding box only when a coarse zone is acceptable. Where the tools accept a
   path/href, prefer referencing the geometry by location over inlining it.
4. **Compute zonal statistics.** Call
   `geo-raster.zonal_statistics(raster_href=..., zones=..., stats=[...],
   crs=...)` to get one `ZoneStat` per zone (Requirement 8.7): `zone_id`,
   `statistics` (the requested names), `no_data`, and a `hint` when one
   applies. **Multi-asset index case:** when
   the index you want to summarize (NDVI/NDWI/SAVI/EVI/NBR/…) lives across
   *separate single-band COGs* — as on Earth Search, where each band is its own
   `.tif` — there is no pre-made index raster to point `zonal_statistics` at.
   Use `geo-raster.zonal_band_math(assets={"B08": ".../B08.tif", "B04":
   ".../B04.tif"}, expression="(B08-B04)/(B08+B04)", zones=..., stats=[...],
   crs=...)`, which computes the true per-pixel index over the zones' window
   and reduces it per zone in one call. Tokens are `B<n>` or `B<n><letter>`
   (e.g. `B8A`). The zones are in the assets' CRS unless `crs` names theirs.
   The asset files must share one pixel grid: geo-raster doesn't resample, so
   for Sentinel-2 SWIR indices (NBR, NDMI, NDBI) pair the 20 m bands (B8A with
   B11 or B12), not the 10 m B08; mixing resolutions is a validation error.
5. **Handle no-data zones.** For any zone with no overlapping raster cells,
   confirm a no-data indication (e.g. `None`-valued statistics) is returned for
   that zone while every other zone still receives its statistics
   (Requirement 8.8). Do not drop or fail the whole request because one zone is
   empty. When every zone is `no_data` and each result carries a `hint`, the
   zones looked like lon/lat on a projected raster: the hint names the
   raster's CRS, so re-run with `crs="EPSG:4326"` (or transform the zones).
6. **Emit GeoParquet.** Write the per-zone results as GeoParquet via
   `geo-formats.to_geoparquet(...)`, preserving the zone identifier, the
   computed statistics, and the no-data flags (Requirement 12.3).

## Notes

- CRS alignment is the most common source of silent errors here — always
  reproject explicitly and keep axis order correct (`crs-handling` skill).
- Vector complexity is a distinct scaling axis from raster size: a small raster
  window with a very high-vertex zone can fail on the inline geometry payload
  alone. Reduce the geometry first (`geo-ops.simplify`) and reproject the
  *reduced* geometry, not the full perimeter (`geometry-complexity` and
  `crs-handling` skills).
- Validate inputs first: a malformed raster/zone geometry must yield an
  `Error_Taxonomy` validation error with no partial output.
- Performance: the default engine is pure-Python (dependency-light). Installing
  geo-raster's optional `fast` extra (`./packages/geo-raster[fast]`) enables a numpy-accelerated zonal engine
  (same results, verified by a differential test) that is markedly faster on
  larger windows and many-zone requests — worthwhile for interactive and
  mid-size work.
- Scale boundary: for planetary-scale zonal statistics (very large rasters or
  huge zone sets), do not push the single-process engine — route the job through
  `aws-geo-compute` (`large-zonal-statistics` → Amazon EMR with Apache Sedona).
