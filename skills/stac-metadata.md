---
name: stac-metadata
description: "Proper STAC item/asset metadata: datetime, bbox, collections."
activation:
  - "**/*stac*"
  - "catalog code"
---

# STAC Metadata

Encoded best practice for the Geospatial Power Pack: when discovering or
producing **SpatioTemporal Asset Catalog (STAC)** records, get the metadata
right. Searches and downstream analysis are only as sound as the `datetime`,
`bbox`, and `collection` fields they rely on.

## Activation context

This skill applies to files matching `**/*stac*` and to catalog code — anything
that searches STAC APIs (`geo-stac`) or builds STAC Items/Collections.

## The STAC model in one paragraph

A **Collection** groups related Items and declares shared metadata (license,
providers, spatial/temporal `extent`, summaries). An **Item** is a GeoJSON
Feature describing one spatiotemporal observation; it carries `geometry`,
`bbox`, a `datetime` (or `start_datetime`/`end_datetime` range), `properties`,
and one or more **Assets**. An **Asset** is a pointer (href) to actual data
(e.g. a COG band) with `type`, `roles`, and optional `eo:bands` / `raster:bands`.

## Required / high-value fields

- **`datetime`** — RFC 3339, UTC (`Z`). For an acquisition window, set
  `datetime: null` and provide both `start_datetime` and `end_datetime`. Never
  emit a naive local timestamp.
- **`bbox`** — `[west, south, east, north]` in **WGS84 (EPSG:4326), lon/lat
  order**, and consistent with `geometry`. Handle antimeridian crossings per the
  STAC/GeoJSON rules rather than emitting a bbox that wraps the globe.
- **`geometry`** — valid GeoJSON in lon/lat; must agree with `bbox`.
- **`collection`** — every Item references the Collection id it belongs to, and
  that Collection exists.
- **`properties`** — include relevant extensions (`eo:cloud_cover`, `gsd`,
  `proj:epsg`, `view:*`) so queries can filter precisely.
- **Assets** — give each a stable `href`, correct media `type` (e.g.
  `image/tiff; application=geotiff; profile=cloud-optimized` for COGs), and
  meaningful `roles` (`data`, `overview`, `thumbnail`, `metadata`).

## Searching STAC well (`geo-stac`)

- Constrain by **`collections`, `bbox`/`intersects`, and `datetime`** to keep
  result sets small and relevant.
- Filter and order in the catalog instead of fetching everything and
  filtering client-side: `stac_search`'s **`max_cloud_coverage`** (0-100,
  inclusive; sent as the STAC Query extension `eo:cloud_cover lte`) and
  **`sortby`** (for example `"eo:cloud_cover"` for least cloudy first, or
  `"-datetime"` for newest first). geo-stac doesn't offer CQL2 filters, and
  Earth Search silently ignores them. Other property predicates (platform,
  EPSG) are filtered on the returned items.
- `stac_search` pages through the catalog for you, up to `limit` (default 100,
  at most 1,000). A full Earth Search item is about 21 KB, so for large result
  sets pass **`summary=true`** with **`assets=[...]`** (for example
  `["red", "nir"]`) to get compact items with only the hrefs you need.
  Paging follows `next` links only on the catalog's own scheme, host and
  port; a cross-host `next` link is an error that names both hosts. A catalog
  that keeps returning `next` links past `limit` also stops with an error.
- `stac_search` returns `{number_matched, returned, truncated, items}`.
  **Check `truncated` before counting or summarizing.** Catalogs return the
  newest items first, so a truncated result is missing the oldest dates, and
  per-month counts from it are wrong. Use `number_matched` for the total
  (it is `null` for catalogs that report no count, such as Planetary
  Computer and Copernicus), and raise `limit` (at most 1,000, with
  `summary=true`) or search each period separately for per-period counts.
  `stac_search_multi` reports `returned` and `truncated` the same way, plus
  each catalog's `number_matched` and `truncated` in `sources`.
- A catalog rejection (HTTP 4xx, for example a timestamp without a time zone)
  is an error, not an empty result; fix the request rather than treating it as
  "no data".
- The Power Pack searches across **Earth Search (Element84), MS Planetary
  Computer, NASA CMR-STAC, Copernicus Data Space, USGS** — treat per-source
  failures as graceful degradation (`partial=True` with provenance), not a hard
  error.
- **Carry provenance forward.** After discovery, summarize which source/collection
  each chosen asset came from so analysis stays auditable.

## Producing STAC records

- Build the **Item geometry/bbox from the actual data footprint**, not a rough
  guess.
- Point assets at **cloud-optimized** files (COG/GeoParquet) and set the media
  `type` accordingly.
- Validate against the STAC spec (and any declared extensions) before publishing
  to a catalog.

## Validation

Malformed catalog input — a start-after-end time range, an out-of-range or
malformed bbox, an unparseable datetime — is rejected with an `Error_Taxonomy`
**validation** error and produces no partial output (Property 4 / Requirements
2.7, 15.5).
