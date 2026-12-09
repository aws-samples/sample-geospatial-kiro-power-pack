# Lab 10 — Generate satellite embeddings (solution)

Servers: `geo-foundation-models` (`embed_assets`, `lookup_embeddings`) / `geo-embedding-search` (`store_embedding`) · Starter data: `exercises/07-embeddings/tile_locations.json`

The default embedding backend is the `deterministic-local` stand-in. Its vectors are reproducible (the same pixels always give the same vector), but each one is seeded from a hash of the pixels, so the values carry **no landscape meaning**: any two different tiles score a cosine similarity of about 0, whatever they show. The similarity ranges and rankings below hold only for real vectors. `lookup_embeddings` returns real, published Clay v1.5 vectors, for June 2024 and June 2025 only; the ranges quoted were measured with it on 2026-12-09.

## Exercise 1 — Generate your first embedding

**Prompt:** *"Generate a Clay v1.5 embedding for a Sentinel-2 tile over downtown Denver (-105.0, 39.74, -104.98, 39.76) using bands B02, B03, B04, and B08. What dimensionality is the output?"*

**Tool:** `geo-foundation-models` → `embed_assets(assets=[<B02 href>, <B03 href>, <B04 href>, <B08 href>], model="Clay-v1.5", window_bbox=[500000, 4398900, 501714, 4401120])`, with the band hrefs of one scene that covers downtown (for example `denver_summer_2024` in `exercises/04-band-math/scene_urls.json`). `embed_assets` reads the window from each single-band file server-side; `embed_tile` would need the pixels inline. `window_bbox` is the tile's `bbox_utm` (EPSG:32613), because the window must be in the file's CRS and `embed_assets` has no `crs` parameter. The lon/lat box fails with `window_bbox does not overlap asset`; convert it with `geo-ops` `transform_crs`, or use `bbox_utm`.

**Expected output:** `{"model": "Clay-v1.5", "dimension": 1024, "vector": [...1024 floats...], "backend": "deterministic-local", "structure_only": false}`. The stand-in has the real model's dimension without GPU cost, and a real-weight backend keeps the same API. For a real vector of the same place, `lookup_embeddings(bbox=[-105.0, 39.74, -104.98, 39.76], start="2024-06-01", end="2024-06-30", product="scene")` returns published 1024-d Clay v1.5 records (`id`, `model`, `dimension`, `vector`, `metadata`). Each lookup reads large files: allow tens of seconds to minutes outside us-west-2, and about 500 MiB of memory.

## Exercise 2 — Compare two locations

**Prompt:** *"Generate embeddings for two tiles: 1) Downtown Denver (urban), 2) Rocky Mountain National Park (forest). Calculate the cosine similarity between them. Are they similar or different?"*

**Tool:** `geo-foundation-models` → `embed_assets` (×2, each with its tile's `bbox_utm` and a scene that covers it) then cosine similarity in code; or `lookup_embeddings` (×2) for real vectors.

**Expected output:** under `deterministic-local`, a cosine near 0, the same as for any two different tiles, so it says nothing about the landscapes. With real Clay v1.5 vectors, rank pairs instead of applying a fixed cut: different landscapes scored 0.43–0.83 and neighboring cells of one landscape 0.87–0.98, so urban against forest should rank below the same-landscape pairs. Use clear, full-coverage scenes (`s2:nodata_pixel_percentage` near 0 in the full STAC item): records from scenes about half nodata scored 0.93–1.00 against each other whatever the landscape.

## Exercise 3 — Compare similar areas

**Prompt:** *"Generate embeddings for: 1) A suburban area in Denver (Lakewood), 2) A similar suburban area in Phoenix. How similar are their embeddings compared to the urban-vs-forest comparison?"*

**Tool:** `geo-foundation-models` → `embed_assets` (×2) then cosine similarity, or `lookup_embeddings` (×2). Phoenix is in UTM zone 12N, so its scene and `bbox_utm` are in EPSG:32612.

**Expected output:** under the stand-in, again a cosine near 0, indistinguishable from Exercise 2. With real vectors, the suburb pair should rank above the urban-vs-forest pair, but expect overlap: across Denver-area landscapes, different-landscape pairs spread from 0.43 to 0.83. The comparison is a ranking, not a fixed threshold.

## Exercise 4 — Store embeddings for search

**Prompt:** *"Generate embeddings for 5 different landscape types around Denver (downtown, suburban, park, agricultural, mountainous) and store them in the embedding search index with metadata labels."*

**Tools:** `geo-foundation-models` → `embed_assets` (or `lookup_embeddings`), then `geo-embedding-search` → `store_embedding(embedding=<vector>, metadata={"label": ...})`.

**Expected output:** five 1024-d vectors stored with `label` metadata (downtown, suburban, park, agricultural, mountainous). This seeds the searchable index that Lab 12 queries. The default store is in memory, so the index lasts only while the `geo-embedding-search` server process runs; set `LANCEDB_URI` or `OPENSEARCH_URL` for a durable store.

## Exercise 5 — Examine provenance

**Prompt:** *"Show me the provenance metadata from the last embedding generation. What backend was used? Is the vector a real model output?"*

**Tool:** none extra: the provenance is part of each embedding result. No tool returns an input hash or a model version.

**Expected output:** the result's `model` (`Clay-v1.5`), `backend` (`deterministic-local`) and `structure_only` (`false` when pixels were read). `deterministic-local` means the vector is a stand-in, not real inference: same input → same vector, which makes runs reproducible but not meaningful. A `lookup_embeddings` record names its source in `metadata` (`datetime`, `bbox`, `source_asset`).

## Checkpoint answers

- Generated an embedding and understand its structure (1024-d vector) ✅
- Compared embeddings across landscape types, and know the stand-in's values carry no landscape meaning (rankings need real vectors) ✅
- Stored embeddings in the search index ✅
- Examined provenance metadata (`backend`, `structure_only`) ✅
