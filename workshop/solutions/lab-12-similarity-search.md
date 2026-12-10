# Lab 12 — Embedding search (find similar areas) (solution)

Server: `geo-embedding-search` (`search_embeddings`) · Builds on the embedding index seeded in Lab 10. The default store is in memory, so that index exists only while the same `geo-embedding-search` server process runs (re-run Lab 10 Exercise 4 after a restart), unless `LANCEDB_URI` or `OPENSEARCH_URL` configures a durable store.

`embed_assets` windows are in the file's CRS and the tool has no `crs` parameter: use a tile's `bbox_utm` from `exercises/07-embeddings/tile_locations.json`, or convert a lon/lat box with `geo-ops` `transform_crs`. `lookup_embeddings` takes lon/lat boxes.

The default embedding backend is the `deterministic-local` stand-in, whose vectors carry **no landscape meaning**: any two different tiles score a similarity of about 0, so stand-in rankings are effectively random (if reproducible). The patterns below hold only for real vectors, such as the Clay v1.5 records from `lookup_embeddings` (June 2024 and June 2025).

## Exercise 1 — Search for similar landscapes

**Prompt:** *"Generate an embedding for a park area in Denver (City Park). Then search for the most similar areas in the embedding index. What does the system find?"*

**Tools:** `geo-foundation-models` → `embed_assets` (or `lookup_embeddings`), then `geo-embedding-search` → `search_embeddings(query=<vector>, k=5)`.

**Expected output:** up to 5 hits, each `{"id", "similarity", "embedding", "metadata"}`, in descending `similarity`. With real vectors, the top matches are other green/vegetated tiles (parks, golf courses) stored in Lab 10, and urban and mountain tiles rank lower: search matches by landscape meaning, not keywords. Under the stand-in the order is arbitrary.

## Exercise 2 — Find similar urban patterns

**Prompt:** *"Embed a tile from Denver's downtown core (mixed high-rise and commercial). Search for similar urban patterns. Do the results make sense?"*

**Tools:** `geo-foundation-models` → `embed_assets` (or `lookup_embeddings`), then `geo-embedding-search` → `search_embeddings`.

**Expected output:** with real vectors, dense urban tiles rank highest, suburban tiles moderate, rural/natural tiles poor — a sensible gradient that confirms the embedding captures built-environment density.

## Exercise 3 — Anomaly detection

**Prompt:** *"Generate embeddings for a grid of H3 cells across Denver at resolution 8. For each cell, find its nearest neighbors. Which cells are most UNLIKE their neighbors (highest distance to nearest match)?"*

**Tools:** `geo-foundation-models` → `lookup_embeddings` for the area (real vectors, one record per scene or MajorTOM cell) or `embed_assets` per H3 cell box, then `geo-embedding-search` → `store_embedding` and `search_embeddings` per cell (nearest-neighbor similarity). The H3 cell ids and boxes come from code (`index_cell` per point, `h3.cell_to_boundary` for the hexagon's vertices, which are lon/lat in `(lat, lng)` order). `lookup_embeddings` takes that lon/lat box as is. `embed_assets` reads `window_bbox` in the file's CRS and has no `crs` parameter, so convert each hexagon's box to the scene's UTM CRS first (EPSG:32613 for Denver), with `geo-ops` `transform_crs` or pyproj in code, and pass the bounds of the result; a lon/lat box fails with `window_bbox does not overlap asset`.

**Expected output:** with real vectors, the outlier cells are the ones whose nearest match (other than themselves) is still far in embedding space — e.g. a park surrounded by dense urban, a construction site, or a lone industrial parcel. Low nearest-neighbor similarity = anomaly. Under the stand-in every cell looks like an outlier.

## Exercise 4 — Temporal anomaly

**Prompt:** *"Take the baseline forest embedding from Lab 11. Store it. Then take the more recent embedding. Search the index — does the recent embedding still match the baseline? If not, something changed."*

**Tools:** `geo-embedding-search` → `store_embedding` (baseline) then `search_embeddings` (recent).

**Expected output:** with real vectors, if the landscape is unchanged, the recent embedding returns the baseline as its top match with high similarity (the same cell a year apart scored 0.976–0.996); if similarity has dropped, the baseline no longer tops the results — the same-tile-different-time signal that change occurred. Under the stand-in the baseline scores a similarity near 0 whether or not anything changed.

## Exercise 5 — Build a reference library

**Prompt:** *"Create a reference library of 5 land-use types with their embeddings: 1) Dense urban, 2) Suburban residential, 3) Park/green space, 4) Agriculture, 5) Mountain/forest. Store each with descriptive metadata. Then classify a new tile by finding its closest reference."*

**Tools:** `geo-foundation-models` → `embed_assets` or `lookup_embeddings` (×5 + query), `geo-embedding-search` → `store_embedding` then `search_embeddings(k=1)`.

**Expected output:** five labeled reference vectors, and a new tile classified by its nearest reference's `metadata` label (with real vectors, e.g. a suburban query returns "Suburban residential"). This is nearest-neighbor classification with no training — just labeled examples.

## Checkpoint answers

- Searched for similar areas using embedding vectors ✅
- Performed anomaly detection (outliers in embedding space) ✅
- Built a reference library for classification ✅
- Understood how temporal + spatial search combine ✅
