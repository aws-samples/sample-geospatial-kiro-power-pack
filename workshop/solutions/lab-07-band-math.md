# Lab 07 — Raster band math (NDVI, NDWI, NDBI) (solution)

Server: `geo-raster` · Starter data: `exercises/04-band-math/scene_urls.json`

Pixel values vary by scene and date; the ranges below are what correct indices look like over Denver. The numbers quoted were measured on 2026-12-09 over the City Park window of the starter scenes.

On Earth Search every Sentinel-2 band is its own single-band COG, so the labs bind each band token to its file with `band_math(assets={...})`. (With `asset_href`, `B<n>` means band n of one multi-band file, and `B04` on a one-band file is an error that points to `assets`.) Window boxes are in the file's CRS (UTM 13N, EPSG:32613, for these scenes) unless the window names its `crs`. `read_window` and `band_math` return at most 262,144 values per call by default (`GEO_RASTER_MAX_WINDOW_VALUES`), about 5 × 5 km at 10 m; for statistics over a larger area, use `zonal_band_math`.

## Exercise 1 — Calculate NDVI

**Prompt:** *"Calculate NDVI for a Sentinel-2 scene over Denver using the formula (B08 - B04) / (B08 + B04). Use a scene from June 2024. Show me the value range and explain what different values mean."*

**Tool:** `geo-raster` → `band_math(assets={"B08": <B08 href>, "B04": <B04 href>}, expression="(B08 - B04) / (B08 + B04)", window={"bbox": [-104.9841, 39.7256, -104.9257, 39.7706], "crs": "EPSG:4326"})`, with the hrefs of `denver_summer_2024` from `scene_urls.json`. The box is the 5 km City Park square; `"crs": "EPSG:4326"` has it transformed to the file's UTM grid. Without `crs`, a lon/lat box is rejected with an error that names the file's CRS (EPSG:32613).

**Expected output:** a single-band float64 NDVI array of about 500 × 500 pixels with values in `[-1, +1]`; the June 16, 2024 scene gave -0.44 to 0.91, mean 0.37. Parks and irrigated areas sit at 0.6–0.9, grassland at 0.3–0.6, and pavement and water below 0.1 (water goes negative). The explanation should tie high NIR + low Red to healthy vegetation. The full array is a large response (about 5 MB of JSON); for the AOI-wide picture, ask for per-neighborhood statistics with `zonal_band_math` (Lab 08).

## Exercise 2 — Calculate NDWI

**Prompt:** *"Calculate NDWI using the formula (B03 - B08) / (B03 + B08) for the same Denver scene. Where does NDWI show water?"*

**Tool:** `geo-raster` → `band_math(assets={"B03": <B03 href>, "B08": <B08 href>}, expression="(B03 - B08) / (B03 + B08)", window=<the same window>)`.

**Expected output:** an NDWI array where open water reads > 0.3, moist soil sits near 0, and dry land and vegetation go negative: the inverse pattern of NDVI over the same pixels. In the City Park window the park's lakes are the water (max 0.61, mean -0.39). For Sloan's Lake or the South Platte, center a window of the same size on them.

## Exercise 3 — Windowed read (spatial subset)

**Prompt:** *"Read only a 5km x 5km window of the NIR band centered on Denver's City Park (-104.955, 39.748). How many pixels does this represent at 10m resolution?"*

**Tool:** `geo-raster` → `read_window(asset_href=<B08 href>, window={"bbox": [501360, 4397300, 506360, 4402300]})`, using `window_bbox_utm` from `scene_urls.json` (already in the file's CRS), or the lon/lat square with `"crs": "EPSG:4326"`.

**Expected output:** 5000 m ÷ 10 m = 500 pixels per side, so a 500 × 500 window = **250,000 pixels** (uint16). That fits the 262,144-value budget; a 10 × 10 km window (1,000,000 values) is rejected before any pixel is read, with an error that suggests `zonal_statistics` or `zonal_band_math` for area statistics. The read pulls ~1 MB instead of the full 100+ MB band — the payoff of the COG format.

## Exercise 4 — Multiple indices comparison

**Prompt:** *"For the same Denver scene, calculate both NDVI and NDBI (Normalized Difference Built-up Index: (B11 - B8A) / (B11 + B8A)). Where are the highest NDBI values? Do they inversely correlate with high NDVI?"*

**Tool:** `geo-raster` → `band_math(assets={"B11": <B11 href>, "B8A": <B8A href>}, expression="(B11 - B8A) / (B11 + B8A)", window=<the same window>)`. B11 (SWIR) and B8A (narrow NIR) are both 20 m. geo-raster doesn't resample, so NDBI with the 10 m B08 fails with an error that says to use the 20 m bands. NDVI stays on the 10 m grid, so compare the two indices per neighborhood rather than pixel by pixel: run `zonal_band_math` for each index over the same zones (`exercises/05-zonal-stats/denver_neighborhoods.geojson`, `crs="EPSG:4326"`).

**Expected output:** a 250 × 250 NDBI array (the same 5 km window at 20 m). Per neighborhood, NDBI is highest over Downtown (about 0.02) and lowest over City Park West and Washington Park (about -0.16), while mean NDVI runs the other way (0.10 Downtown, 0.45–0.46 in the park neighborhoods): a clear inverse correlation.

## Exercise 5 — Time-series index

**Prompt:** *"Calculate NDVI for Denver in January 2024 and June 2024. What's the seasonal difference? Where is the change most dramatic?"*

**Tool:** `geo-raster` → `band_math(assets=…)` twice over the same window: once with the `denver_winter_2024` B08/B04 hrefs and once with `denver_summer_2024`. Both scenes are on tile 13TDE, so the two arrays share one pixel grid and can be differenced pixel by pixel.

**Expected output:** June NDVI well above January across vegetated zones (City Park window mean 0.20 on January 23 against 0.37 on June 16); the biggest jump is in parks, golf courses, and irrigated/agricultural land (bare/dormant → full canopy), while downtown barely changes. Exact deltas depend on the chosen scenes and cloud cover.

## Checkpoint answers

- Calculated NDVI and can interpret the value range ✅
- Calculated NDWI and identified water bodies ✅
- Performed a windowed read (500×500 = 250,000 pixels) of a COG ✅
- Compared indices between two time periods ✅
