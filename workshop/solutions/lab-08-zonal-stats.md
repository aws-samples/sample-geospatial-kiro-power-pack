# Lab 08 — Zonal statistics and spatial joins (solution)

Servers: `geo-raster` (`zonal_band_math`, `zonal_statistics`) / `geo-ops` (`buffer`, `spatial_join`, `overlay`) · Starter data: `exercises/05-zonal-stats/denver_neighborhoods.geojson`

Values vary with the underlying scene; the rankings below are the expected pattern for Denver.

## Exercise 1 — Average NDVI per neighborhood

**Prompt:** *"Calculate the mean NDVI for each Denver neighborhood from the Lab 07 June scene and the Denver neighborhood boundary polygons. Which neighborhoods have the greenest vegetation?"*

**Tool:** `geo-raster` → `zonal_band_math(assets={"B08": <B08 href>, "B04": <B04 href>}, expression="(B08 - B04) / (B08 + B04)", zones=<denver_neighborhoods.geojson>, crs="EPSG:4326", stats=["mean", "max", "std", "count"])`. Lab 07 produced arrays, not an NDVI file, so there is no NDVI raster for `zonal_statistics` to read; `zonal_band_math` computes NDVI per pixel from the separate B08 and B04 files and reduces it per zone in one call. The zones are lon/lat GeoJSON, so `crs="EPSG:4326"` has them transformed to the raster's UTM grid. (`zonal_statistics(raster_href, zones, stats, band, crs)` is the tool for a single raster, for example one band file.)

**Expected output:** one result per neighborhood, `{"zone_id": ..., "statistics": {"mean": ..., "max": ..., "std": ..., "count": ...}, "no_data": false}`. `std` appears only because it was requested; the default statistics are `min`, `max`, `mean`, `sum` and `count`. The starter features have no `name` property, so `zone_id` is the feature index (`"0"` = Downtown … `"4"` = Stapleton/Central Park). Park-heavy neighborhoods — **City Park West** and **Washington Park** — rank greenest (mean NDVI 0.45–0.46 on June 16, 2024), while **Downtown** ranks lowest (0.10), with Stapleton/Central Park (0.19) and Five Points (0.21) just above it. Absolute values shift with the scene, but the greenest and least green hold. Without `crs`, lon/lat zones match no UTM pixels: every zone comes back `no_data: true` with a `hint` that names the raster's CRS and says to pass `crs="EPSG:4326"`.

## Exercise 2 — Spatial join: buildings near parks

**Prompt:** *"Perform a spatial join between Denver building footprints and park polygons. Which buildings are within 100 meters of a park? What percentage of buildings have park access?"*

**Tools:** `geo-ops` → `buffer` (100 m around parks) then `spatial_join` (intersects predicate).

**Expected output:** each building tagged `near_park: true/false`, plus an overall percentage with park access. The exact share depends on the building/park extent pulled, so report it as a computed figure rather than a fixed number.

## Exercise 3 — Overlay operations

**Prompt:** *"Find the intersection of Denver's flood plain zones with residential land-use areas. What area (in hectares) is both residential AND in a flood plain?"*

**Tool:** `geo-ops` → `overlay` (intersection).

**Expected output:** a polygon layer covering the residential ∩ flood-plain area with a hectare figure. Area must be computed in a projected CRS (UTM 13N / EPSG:32613), not in degrees. Union and difference are available from the same tool for the complementary questions.

## Exercise 4 — Combined pipeline

**Prompt:** *"For Denver County: 1) Get the county boundary, 2) Search for Sentinel-2 imagery, 3) Calculate NDVI, 4) Get neighborhood boundaries, 5) Calculate mean NDVI per neighborhood, 6) Rank neighborhoods by vegetation health"*

**Tools (chained):** `geo-vector` (boundary) → `geo-stac` (scene and its B08/B04 hrefs) → `geo-vector` (neighborhoods) → `geo-raster` (`zonal_band_math` with `crs="EPSG:4326"`, which computes NDVI and the per-neighborhood mean in one call) → ranking.

**Expected output:** a ranked table of neighborhoods by mean NDVI (`statistics.mean`), greenest first (City Park West / Washington Park at the top, Downtown at the bottom) — the same six-step pipeline the capstone builds on, driven by one prompt.

## Exercise 5 — Buffer analysis

**Prompt:** *"Create a 500-meter buffer around all rivers in Denver. How many buildings fall within the river buffer? These are flood-risk buildings."*

**Tools:** `geo-ops` → `buffer` (500 m around river lines) then `spatial_join` / count.

**Expected output:** a river buffer polygon and a count of intersecting buildings flagged as flood-risk — concentrated along the South Platte and Cherry Creek corridors. The count varies with the building layer pulled.

## Checkpoint answers

- Computed zonal statistics (mean NDVI per neighborhood) ✅
- Performed a spatial join (buildings near parks) ✅
- Ran an overlay operation (residential ∩ flood plain) ✅
- Chained 3+ MCP tools in a single analysis workflow ✅
