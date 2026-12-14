# Labs 13–15 — Capstone: vegetation monitoring dashboard (solution)

Servers: `geo-stac`, `geo-vector`, `geo-raster`, `geo-index`, `geo-foundation-models`, `geo-embedding-search`, `geo-query` · Starter data: `exercises/09-capstone-app/`

The capstone spans three labs: design the app with Kiro specs (13), build the ETL pipeline (14), then run and extend it (15). Scene counts and NDVI values vary with live data. Foundation-model tools default to the `deterministic-local` stand-in, whose embeddings and change values carry **no landscape meaning** (any two different tiles score a similarity of about 0 and a change of about 0.5), so the vegetation-loss alerts here come from NDVI differences, and embedding similarities mean something only with real vectors (`lookup_embeddings`, June 2024 and June 2025).

---

# Lab 13 — Spec-driven development (AI-DLC)

## Exercise 1 — Start a spec session

**Prompt:** *"Build a vegetation monitoring dashboard for Denver that shows NDVI trends over time, displays an H3 heatmap of vegetation health, and highlights areas with significant vegetation loss using change detection."*

**Tool:** Kiro spec session (Requirements → Design → Tasks → Implementation).

**Expected output:** Kiro opens a spec and responds with clarifying requirements questions rather than jumping to code.

## Exercise 2 — Answer requirements questions

**Prompt:** answer Kiro's questions — AOI `[-105.1, 39.6, -104.8, 39.9]`, Jan 2024→present monthly, interactive web map, alert on NDVI drop > 0.2 in one month, H3 resolution 9.

**Expected output:** a generated `requirements.md` with REQ-1 (AOI bbox), REQ-2 (monthly temporal coverage), REQ-3 (res-9 H3 heatmap), REQ-4 (change alerts on >0.2 drop), REQ-5 (interactive map + time slider).

## Exercise 3 — Review the design

**Prompt:** *"Review the design. Does the data flow make sense? Are the right MCP tools mapped to each step?"*

**Expected output:** a `design.md` mapping steps to Power Pack tools — `geo-stac` `stac_search` → `geo-raster` `band_math(assets=…)` / `zonal_band_math` → `geo-index` `index_cell` → `geo-raster` `zonal_band_math` → `geo-foundation-models` `detect_change_from_assets` / `change_map` → `geo-embedding-search` `store_embedding`. The NDVI-drop alert is a cut the app applies to the monthly means (no tool takes a threshold). The design is the implementation backend.

## Exercise 4 — Review the task plan

**Prompt:** *"Approve the task plan and begin implementation."*

**Expected output:** a `tasks.md` with 7 tasks (config, STAC search, NDVI pipeline, H3 aggregation, change detection, dashboard, wiring). Tasks 2 and 3 run in parallel; Task 4 depends on 3; Task 5 depends on 4.

## Exercise 5 — Watch code generation

**Expected output:** Kiro implements tasks one at a time — Python that calls the MCP tools, a project structure (config, pipeline, dashboard), sensible file organization — pausing for your review/approval at each task. You stay in control and can redirect at any phase.

---

# Lab 14 — ETL pipeline

## Exercise 1 — Extract: gather source data

**Prompt:** *"For the vegetation monitoring app, search for all available Sentinel-2 scenes over Denver from January 2024 to present with less than 30% cloud cover. List the scenes by month."*

**Tools:** `geo-stac` → `stac_search(bbox=[-105.1, 39.6, -104.8, 39.9], datetime_range=[<month start>, <month end>], collections=["sentinel-2-l2a"], max_cloud_coverage=30, summary=true, assets=["red", "nir", "scl"])`, one call per month; then `geo-vector` for building footprints and park boundaries. Search month by month: from January 2024 to the present this AOI matches about 1,180 items with ≤ 30% cloud (1,182 on Earth Search, measured 2026-12-09), and one `stac_search` call returns at most 1,000 (default `limit` 100; the tool pages for you). `summary=true` with three assets keeps about 50 items under 30,000 characters. Check each month's result: `truncated` should be `false`; if it is `true`, raise `limit` for that month, because the scenes left out are that month's oldest.

**Expected output:** a per-month scene inventory (a few dozen items per month after cloud filtering, across the four MGRS tiles the AOI touches; each has `id`, `datetime`, `cloud_cover`, `mgrs_tile` and the `red`/`nir`/`scl` hrefs) plus the vector "zones" (buildings, parks) that later steps summarize over.

## Exercise 2 — Transform: process the data

**Prompt:** *"For each monthly Sentinel-2 scene: 1) Calculate NDVI, 2) Aggregate to H3 resolution 9, 3) Calculate mean NDVI per H3 cell. Store the results as a time series."*

**Tools:** `geo-index` `index_cell` (H3 res 9 ids) and code that builds each cell's hexagon polygon (`h3.cell_to_boundary`; `geo-index` has no cell-to-polygon tool) → `geo-raster` `zonal_band_math(assets={"B08": <nir href>, "B04": <red href>}, expression="(B08 - B04) / (B08 + B04)", zones=<hexagons>, crs="EPSG:4326", stats=["mean"])` per scene. The zonal tools compute NDVI and the per-cell mean in one call and have their own value budget: each asset's union window (the box around all zones in a call) may hold at most 4,194,304 values, about 20 x 20 km at 10 m, set by `GEO_RASTER_MAX_ZONAL_VALUES`. The 262,144-value budget (`GEO_RASTER_MAX_WINDOW_VALUES`) applies to `band_math` and `read_window`. Thousands of hexagons make a large inline payload, so send them in spatially compact batches (neighboring hexagons together), which also keeps each union window inside the zonal budget. The workshop AOI is about 44 x 33 km, so it takes at least four batches (for example, one per quadrant). Hexagons outside a scene come back `no_data`.

**Expected output:** a `(h3_cell_id, month, mean_ndvi)` time-series table — the app's core dataset.

## Exercise 3 — Transform: detect changes

**Prompt:** *"Compare consecutive months and flag any H3 cell where NDVI dropped more than 0.2. Tag these as 'vegetation_loss_alert'. Include the change magnitude and month."*

**Tools:** NDVI differencing in code over the Exercise 2 time series (no extra tool call). `detect_change_from_assets` and `change_map` measure embedding change, which under the stand-in is about 0.5 everywhere; no tool takes a threshold.

**Expected output:** alert rows where the month-over-month NDVI drop exceeds 0.2 (e.g. 0.65 → 0.40 = 0.25 drop → alert; 0.65 → 0.60 = normal), each with magnitude and month.

## Exercise 4 — Load: populate your app

**Prompt:** *"Load the processed data into DuckDB using geo-query. Create tables for: 1) ndvi_monthly (h3_cell, month, mean_ndvi), 2) change_alerts (h3_cell, month, magnitude, alert_type), 3) zone_summary (zone_name, avg_ndvi, trend_direction)"*

**Tool:** `geo-query` → `spatial_sql(query, engine="duckdb", sources=...)`. DuckDB is geo-query's optional `duckdb` extra: from the repository root, `uv pip install -e "./packages/geo-query[duckdb]"`. Each call opens a fresh in-memory DuckDB and closes it, so tables created in one call are gone in the next. Either create and query the tables in the same call, or have the generated app write its own store (a DuckDB database file, or GeoParquet files via `geo-formats` `to_geoparquet`) and query those files with `spatial_sql(..., sources={"ndvi_monthly": "<path>.parquet"})`.

**Expected output:** the three datasets (`ndvi_monthly`, `change_alerts`, `zone_summary`) in the app's own DuckDB file or GeoParquet files, queryable with SQL.

## Exercise 5 — Export for dashboard

**Prompt:** *"Export the H3 heatmap data as GeoJSON for the web dashboard. Each H3 cell should be a polygon with properties: mean_ndvi, month, alert_status. Also export the change alerts as a separate GeoJSON layer."*

**Tool:** `geo-query` → GeoJSON export.

**Expected output:** `ndvi_heatmap.geojson` (H3 polygons with NDVI/month/alert_status), `alerts.geojson` (loss cells), and `time_series.json` (monthly stats for the slider).

## Exercise 6 — Verify the pipeline end-to-end

**Prompt:** *"Run the complete ETL pipeline from scratch: search → process → index → store → export. Verify that the output files contain valid data and the record counts are reasonable."*

**Expected output:** validation passes — STAC returned scenes across multiple months, NDVI values sit in `[-1, +1]`, H3 cells cover the Denver metro AOI, some change alerts exist, and the GeoJSON files are valid polygon layers.

---

# Lab 15 — Run and explore the application

## Exercise 1 — Start the dashboard

**Prompt:** *"Run the vegetation monitoring dashboard. It should serve on port 8080 so I can access it through the browser."*

**Tool:** run the generated app (e.g. `python app.py --port 8080`) from `exercises/09-capstone-app/`.

**Expected output:** the dashboard serves on `http://localhost:8080` with an interactive Denver map, H3 cells colored by NDVI (green healthy → brown sparse), a monthly time slider, and alert markers on loss cells.

## Exercise 2 — Explore the map

**Expected output:** panning/zooming shows the greenest cells over parks and foothills (as expected); clicking a cell shows its monthly NDVI time series; the slider reveals winter→spring green-up; alerts cluster in specific areas rather than scattering randomly.

## Exercise 3 — Extend with natural language

**Prompt:** *"Add a feature to the dashboard that shows the top 10 H3 cells with the highest vegetation loss this year. Display them as a ranked sidebar list with the cell location and loss magnitude."* (and) *"Add a layer toggle that shows building footprints underneath the H3 grid…"*

**Expected output:** Kiro edits the running app to add a ranked top-10 loss sidebar and a building-footprint toggle layer — natural language extends a live application.

## Exercise 4 — Use the app for new analysis

**Prompt:** *"The alerts are concentrated in the western suburbs. Use the Power Pack to investigate: search for recent satellite imagery over that specific area and generate an embedding. Search for similar areas globally — is this a widespread pattern or localized?"*

**Tools:** `geo-stac` (imagery) → `geo-foundation-models` `embed_assets` (or `lookup_embeddings` for real vectors) → `geo-embedding-search` `search_embeddings`. `embed_assets` has no `crs` parameter, so convert the area's lon/lat box to the scene's UTM CRS (EPSG:32613 for Denver) with `geo-ops` `transform_crs` and pass that as `window_bbox`; `lookup_embeddings` takes the lon/lat box.

**Expected output:** the app reveals a pattern, the Power Pack investigates it, and, with real vectors, similarity search shows whether the western-suburb signal is widespread or localized among the stored embeddings — the analysis → investigation → insight feedback loop. Under the stand-in the similarities are about 0 and answer nothing.

## Exercise 5 — ETL update: add new data

**Prompt:** *"A new month of Sentinel-2 data is available. Run the ETL pipeline for the latest month only and update the dashboard data. The app should show the new month in the time slider without reprocessing everything."*

**Tools:** `geo-stac` (new month) → `geo-raster`/`geo-index` → `geo-query` (append + re-export).

**Expected output:** an incremental run that appends the new month to the app's DuckDB file or GeoParquet files and re-exports GeoJSON; the slider gains the new month with no full reprocessing.

## Exercise 6 — Bonus: add steering rules

**Prompt:** *"Create a Kiro steering rule that ensures anyone modifying the ETL pipeline always validates CRS before spatial operations, always checks NDVI values are in range [-1, +1], and always records provenance for reproducibility."*

**Expected output:** a `.kiro/steering/geo-pipeline-standards.md` file that activates when pipeline code is edited, encoding the CRS-validation, NDVI-range, and provenance rules.

---

## Checkpoint answers

**Lab 13**
- Started a spec session and defined requirements ✅
- Reviewed and approved a design document ✅
- Understood the task dependency structure ✅
- Code generation underway ✅

**Lab 14**
- Extracted source data (STAC + vector) ✅
- Transformed it (NDVI → H3 → time series) ✅
- Loaded into the app's DuckDB or GeoParquet store and exported GeoJSON ✅
- Verified the pipeline end-to-end ✅

**Lab 15**
- Dashboard running locally on port 8080 ✅
- Interacted with the map (cells, time slider) ✅
- Extended the app with a new feature ✅
- Ran an incremental ETL update ✅
- Created a steering rule for pipeline quality ✅
