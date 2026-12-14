# Lab 03 — STAC catalog search (solution)

Server: `geo-stac` · Starter data: `exercises/01-stac-search/search_config.json`

Values from live catalogs vary by date; the shapes below are what a correct result looks like.

## Exercise 1 — Find recent imagery

**Prompt:** *"Search for Sentinel-2 Level-2A imagery over Denver, Colorado from the last 30 days with less than 20% cloud cover"*

**Tool:** `geo-stac` → `stac_search(bbox=[-105.11, 39.61, -104.60, 39.91], datetime_range=[<start>, <end>], collections=["sentinel-2-l2a"], max_cloud_coverage=20, sortby="eo:cloud_cover", summary=true, assets=["red", "nir"])` on Element84 Earth Search. The catalog applies the cloud filter (`eo:cloud_cover` ≤ 20) and returns the least cloudy scenes first. `summary=true` keeps each result small.

**Expected output (shape):** an object with `number_matched` (how many scenes the catalog matched), `returned`, `truncated` (whether `limit` cut the list short) and `items`, a list of scenes, each with:
- `id` (e.g. `S2B_13TEE_20240606_0_L2A`)
- `datetime`
- `cloud_cover` (≤ 20; a full item, without `summary`, has it as `properties["eo:cloud_cover"]`)
- `mgrs_tile` (e.g. `13TEE`): the Denver AOI touches four Sentinel-2 tiles (13SDD, 13SED, 13TDE, 13TEE), so one acquisition date returns up to four items
- `hrefs` for the requested asset keys: `red` (B04) and `nir` (B08), as `https://sentinel-cogs.s3.us-west-2.amazonaws.com/…/B04.tif` URLs. Other Earth Search keys include `blue` (B02), `green` (B03), `nir08` (B8A), `swir16` (B11), `swir22` (B12) and `scl`.

About 20 items is normal for a 30-day window over the city: June 2024 returned 22 items at ≤ 20% cloud (measured 2026-12-09). If zero results, widen the date range or raise `max_cloud_coverage`.

**Landsat variant prompt:** *"Find the most recent Landsat 8 scene covering the Amazon rainforest near Manaus, Brazil"* → one `landsat-c2-l2` item near (-60.02, -3.10).

## Exercise 2 — Understand the results

**Prompt:** *"For the first Sentinel-2 result, show me what bands are available and their spatial resolution"*

**Expected output:** B02/B03/B04/B08 at 10 m; B05/B06/B07/B8A/B11/B12 at 20 m; B01/B09 at 60 m. Key point: NDVI/NDWI use the 10 m bands. SWIR (B11/B12) is 20 m, and geo-raster doesn't resample, so pixel-aligned math pairs 20 m bands with each other (for example B8A with B11 or B12) rather than with the 10 m B08.

## Exercise 3 — Cloud-Optimized GeoTIFF URLs

**Prompt:** *"Give me the S3 URL for the NIR band (B08) of the first Sentinel-2 result"*

**Expected output:** the item's `nir` asset, an `https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/<zone>/<band>/<square>/YYYY/M/<scene-id>/B08.tif` URL (for example `…/13/T/DE/2024/6/S2B_13TDE_20240616_0_L2A/B08.tif`; the month isn't zero-padded). It is a COG, so downstream labs read only the needed window via HTTP byte-range requests, with no AWS credentials.

## Exercise 4 — Time-series discovery

**Prompt:** *"Find all Sentinel-2 scenes over Denver from January 2024 to June 2024 with less than 30% cloud cover. How many scenes are available?"*

**Tool:** `geo-stac` → `stac_search(..., datetime_range=["2024-01-01", "2024-06-30"], max_cloud_coverage=30, summary=true, limit=500)`. The default `limit` is 100, so pass a higher one (up to 1,000) to get every scene; the tool pages through the catalog automatically. `number_matched` gives the total directly, and `truncated: false` confirms `items` holds every match. With the default limit, the result says `truncated: true` and holds only the newest 100 scenes, so counts per month from it would miss the earliest months.

**Expected output:** a count with dates spread across the period. On the exercise AOI `[-105.11, 39.61, -104.60, 39.91]`, Earth Search matched **158 items** with ≤ 30% cloud for January-June 2024 (292 without the filter), across 51 acquisition dates and four MGRS tiles (measured 2026-12-09). Group the results by date, or keep one `mgrs_tile`, to count distinct overpasses. This is the temporal baseline the change-detection labs reuse.

## Checkpoint answers

- Searched a STAC catalog and got scene results ✅
- Identified bands + resolutions ✅
- Understood results point to S3 COGs ✅
