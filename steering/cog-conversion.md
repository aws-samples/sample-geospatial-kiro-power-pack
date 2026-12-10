---
name: cog-conversion
description: >-
  Convert a raster to a Cloud-Optimized GeoTIFF: read -> validate -> to_cog
  (overviews) -> verify pixel-exact round-trip -> write to silver/gold.
inclusion: fileMatch
fileMatchPattern:
  - "**/*.tif"
  - "**/*.tiff"
  - "**/*cog*"
  - "**/*convert*"
---

# Steering Workflow: COG Conversion

Produce a valid Cloud-Optimized GeoTIFF (COG) from a source raster, verify the
conversion is loss-free, and promote the result to a cloud-optimized location.

- Provider tools: `geo-formats.to_cog`, `geo-formats.validate_format`
- Requirements: 8.4 (produce COG), 12.2 (raster output is COG), 12.7 (stop and
  remove partial output on write failure), 15.3 / Property 2 (pixel-exact
  round-trip including nodata)
- Related skills: `cloud-optimized-formats`, `crs-handling`, `tiling`

## Prerequisites

- Python 3.10 or higher.
- The `geo-formats` server installed and registered in `mcp.json` (e.g.
  `uvx --from ./packages/geo-formats geo-formats`, or `uv pip install -e ./packages/geo-formats`), which
  provides `to_cog` and `validate_format`.
- Familiarity with raster data formats (GeoTIFF/COG) and nodata handling.
- Amazon S3: `to_cog` reads an `s3://` source anonymously, which works for
  public buckets; a private bucket needs the operator to set
  `GEO_FORMATS_USE_AWS_CREDENTIALS=true`. Writing an `s3://` output uses the
  AWS credentials in `mcp.json`. Local file paths need neither.

## Activation

Active when the open/edited file matches a raster (`**/*.tif`, `**/*.tiff`) or a
COG/conversion script (`**/*cog*`, `**/*convert*`). If steps cannot be
presented, deactivate and report this workflow name plus the reason. Deactivate
when the triggering file no longer matches.

## Steps (in order)

1. **Identify source and destination.** Resolve the source raster href and the
   destination href. Prefer reading metadata only (band count, dtype, CRS,
   nodata, block layout) from S3 byte ranges — do not copy the full asset to
   local storage for inspection (Requirement 12.1). `to_cog` itself copies an
   `s3://` or `http(s)://` source to a temporary file (at most
   `GEO_FORMATS_MAX_DOWNLOAD_BYTES`, default 512 MiB) and deletes it
   afterwards. It refuses loopback, link-local and private hosts unless the
   operator lists them in `GEO_ALLOW_PRIVATE_HOSTS`.
2. **Check the source is convertible.** `validate_format` accepts only `COG`
   and `GeoParquet`, so there is no separate check for a plain GeoTIFF. If the
   source may already be a COG, `geo-formats.validate_format(href=src,
   fmt="COG")` tells you whether conversion is needed. Otherwise `to_cog`
   checks the source itself before it reads any pixel, and returns a
   `VALIDATION` error that names the problem. It refuses:
   - formats other than GeoTIFF, PNG, JPEG, Erdas Imagine (HFA), Arc/Info
     ASCII grid, BMP and GIF (for example JPEG 2000, netCDF and VRT);
   - a source whose header declares more than `GEO_FORMATS_MAX_COG_VALUES`
     values (width × height × bands; default 1,073,741,824, a 32768 × 32768
     raster);
   - a remote source larger than the download cap;
   - a local path that is not a regular file, and schemes other than local
     paths, `file://`, `s3://` and `http(s)://`.

   On such an error, stop and report it to the user, including any setting it
   names. Do not convert the file with your own GDAL or rasterio code instead;
   the user or operator decides whether to convert it another way or to raise
   the limit.
3. **Convert to COG with overviews.** Call
   `geo-formats.to_cog(src_href=src, dst_href=tmp_or_dst, overviews=True)`.
   Use internal tiling, compression, and overview pyramids appropriate to the
   data (preserve the source nodata value). Write to a temporary or staging
   path first.
4. **Verify the output is a valid COG.** Call
   `geo-formats.validate_format(href=dst, fmt="cog")` and confirm the
   cloud-optimized structure (tiled, overviews present, valid IFD layout).
5. **Verify the pixel-exact round-trip.** Read the COG back and confirm that, for
   every band, pixel values equal the source exactly — including nodata-flagged
   pixels (Requirement 15.3, Property 2). If any pixel differs, treat the
   conversion as failed.
6. **Handle write/verify failure.** On a write or verification failure, stop,
   remove any partial output that was written, and return the `Error_Taxonomy`
   error (Requirement 12.7). Do not leave a partial COG behind.
7. **Promote to silver/gold.** On success, write/move the verified COG to its
   cloud-optimized silver or gold S3 location and record provenance (source
   href, conversion parameters, destination href).

## Notes

- Always write raster outputs as COG (Requirement 12.2); never emit a plain,
  non-tiled GeoTIFF from this workflow.
- Keep the nodata value explicit through every step so masked pixels round-trip
  exactly.
- `to_cog` streams the conversion block by block, so its memory stays within
  GDAL's block cache (`GDAL_CACHEMAX`) whatever the raster size.
