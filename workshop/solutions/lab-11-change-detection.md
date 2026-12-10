# Lab 11 — Change detection (temporal analysis) (solution)

Server: `geo-foundation-models` (`detect_change_from_assets`, `change_map`) · Starter data: `exercises/08-change-detection/baseline_tiles.json`

The default model backend is the `deterministic-local` stand-in. Its change values are reproducible, but they carry **no landscape meaning**: any two differing tiles score a change of about 0.5, and only identical tiles score 0. So under the stand-in every cut and ranking below comes out flat. The expected patterns hold only with a real-weight backend (or, for similarities, real Clay v1.5 vectors from `lookup_embeddings`, June 2024 and June 2025 only). No change tool takes a threshold: a threshold is a cut you apply to the returned `change` values.

Both dates must be scenes of the same MGRS tile, so their files share one pixel grid. Boxes are in the file's CRS and these tools have no `crs` parameter: pass each tile's `bbox_utm` (EPSG:32613), or convert the lon/lat `bbox` with `geo-ops` `transform_crs`.

## Exercise 1 — Detect seasonal change

**Prompt:** *"Run change detection between January 2024 and June 2024 for the Denver metro area (-105.1, 39.6, -104.8, 39.9). Use a threshold of 0.3. What changes does it find?"*

**Tool:** `geo-foundation-models` → `change_map(raster_href_a=<January B08 href>, raster_href_b=<June B08 href>, model="Clay-v1.5", aoi_bbox=[491414, 4383363, 517171, 4416677])` with the 13TDE scenes from `exercises/04-band-math/scene_urls.json`, then keep the cells whose `change` is above 0.3. `change_map` takes one file per date (Earth Search stores one band per file) and splits the box into 256-pixel cells; it clips the box to the scene, so this pair covers the part west of -104.88° and north of about 39.66°.

**Expected output:** `{"cells": [{"row", "col", "bbox", "change", "structure_only"}, ...], "rows", "cols", "cell_count", "calibrated": false, "caveat": ..., "backend": "deterministic-local", ...}`. Under the stand-in every cell's `change` is about 0.5, so the 0.3 cut keeps them all and tells you nothing; `calibrated: false` and the `caveat` say so, and `require_real_backend=true` makes the call refuse instead. With a real-weight backend, expect high-change cells over vegetation green-up (deciduous bare → canopy), agricultural fields (bare soil → crops) and snow melt in the foothills, with stable built areas below the cut.

## Exercise 2 — Urban development detection

**Prompt:** *"Run change detection on a known development area. Use the area around Denver International Airport where new construction has been ongoing. Compare 2023 to 2024. Set threshold to 0.4 to catch only significant structural changes."*

**Tool:** `geo-foundation-models` → `detect_change_from_assets(model="Clay-v1.5", assets_a=[2023 B02, B03, B04, B08 hrefs], assets_b=[2024 hrefs], window_bbox=[523936, 4408927, 532517, 4416727])`, with June scenes of tile 13TEE for both years, then compare `change` with 0.4. The window (about 860 × 780 pixels) fits the 1024 × 1024-pixel limit of one embedding tile.

**Expected output:** `{"change": ..., "model": "Clay-v1.5", "dimension": 1024, "backend": "deterministic-local", "structure_only": false, "caveat": ...}`. Under the stand-in `change` is about 0.5, above the cut whatever happened on the ground. With a real-weight backend, expect high change where bare soil became buildings or pavement near DIA and moderate-to-high change on agricultural→suburban transitions, while already-built parcels fall below 0.4. Raising the cut filters out seasonal noise so only structural change survives.

## Exercise 3 — Multi-area comparison

**Prompt:** *"Run change detection for 3 different areas: 1) Downtown Denver (stable urban), 2) Eastern suburbs (active development), 3) Mountain foothills (natural). Which area shows the most change? Does this match expectations?"*

**Tool:** `geo-foundation-models` → `change_map` for each of the three `bbox_utm` boxes (the suburbs and foothills boxes are about 1,112 pixels tall, too big for one `detect_change_from_assets` window), then the mean `change` per area. Passing the area as a `zones` polygon in the same UTM coordinates returns its `mean_change` and `max_change` directly.

**Expected output:** under the stand-in, all three areas score about 0.5, so there is no ranking. Only with a real-weight backend expect **eastern suburbs** highest (active construction), mountain foothills moderate (seasonal vegetation), and **downtown** lowest (stable built environment). Development happens at the margins, not the core.

## Exercise 4 — Quantify change magnitude

**Prompt:** *"For the highest-change area from Exercise 3, show me the change magnitude values and the dominant change type classification. What physical process does this represent?"*

**Tool:** `geo-foundation-models` → `change_map` on the eastern-suburbs box, with the area as a `zones` polygon.

**Expected output:** each cell's `change` on a 0–1 scale, the zone's `{"zone_id", "mean_change", "max_change", "tile_count"}`, and `calibrated` plus a `caveat`. No tool classifies the type of change: naming the process (for example bare soil or agriculture converting to built structures, that is urbanization) is the analyst's job, for example by comparing the two dates' NDVI and NDBI from Lab 07 over the high-change cells.

## Exercise 5 — Build a monitoring baseline

**Prompt:** *"Create a baseline embedding for a forest area west of Denver. Then compare it against a more recent observation. If the similarity drops below 0.85, flag it as potential deforestation."*

**Tool:** `geo-foundation-models` → `embed_assets` for the baseline and the monitor scene over `forest_west_baseline`'s `bbox_utm`, then cosine similarity in code, then the 0.85 check.

**Expected output:** under the stand-in the cosine similarity of the two dates is about 0, so the alert always fires: the stand-in can't support monitoring. With real vectors (`lookup_embeddings` for June 2024 and June 2025), the same cell a year apart scored 0.976–0.996, so an unchanged forest stays above 0.85 and a drop **below 0.85** is worth investigating. Use clear, full-coverage scenes; partly empty scenes distort the similarity. This baseline → monitor → alert loop is the template for any early-warning system.

## Checkpoint answers

- Ran change detection between two time periods ✅
- Can interpret `change` values, and know a threshold is a cut you apply to them ✅
- Know that change rates across land-use types (suburbs > foothills > downtown) show up only with a real-weight backend ✅
- Understood the baseline-monitoring pattern for alerts (similarity < 0.85, with real vectors) ✅
