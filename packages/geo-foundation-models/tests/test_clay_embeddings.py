"""Tests for the open Clay v1.5 embedding lookup (``lookup_embeddings``).

The selection / partition-pruning / bounding logic is exercised with an
injected mock reader so no network or ``pyarrow`` S3 I/O is required (the
default reader against a local GeoParquet mirror is in
``test_clay_reader_local.py``). Opt-in live tests (``RUN_LIVE_CLAY=1``) read a
few real records from the open dataset to confirm the default S3 reader path
end to end, for both products.
"""

from __future__ import annotations

import os

import pytest

from geo_common.errors import ErrorCategory, ValidationError

from geo_foundation_models.clay_embeddings import (
    AVAILABLE_PERIODS,
    CLAY_V15_DIMENSION,
    CLAY_V15_MODEL_NAME,
    S3ParquetEmbeddingReader,
    geohash_l2_partitions,
    gzd_partitions,
    lookup_embeddings,
    periods_in_range,
)
from geo_foundation_models.models import EmbeddingRecord

# A small bbox in San Francisco (UTM zone 10, band S -> GZD "10S").
SF_BBOX = (-122.45, 37.74, -122.39, 37.80)

# Denver-area boxes. Lakewood is covered by band-S tiles; Downtown Denver and
# City Park (39.74-39.76°N, band S) are only covered by band-T tiles (13TDE,
# 13TEE) that reach south of 40°N. All three are in geohash_l2 cell "9x".
LAKEWOOD_BBOX = (-105.10, 39.70, -105.08, 39.72)
DOWNTOWN_DENVER_BBOX = (-105.00, 39.74, -104.98, 39.76)
CITY_PARK_BBOX = (-104.96, 39.74, -104.94, 39.76)


def _row(i: int) -> dict:
    return {
        "chips_id": "chip-%d" % i,
        "cell_id": "cell-%d" % i,
        "stac_item_id": "S2_item_%d" % i,
        "collection": "sentinel-2-l2a",
        "datetime": "2024-06-15T18:00:00Z",
        "embedding": [0.01 * i] * CLAY_V15_DIMENSION,
        "bbox": {"xmin": -122.44, "ymin": 37.75, "xmax": -122.43, "ymax": 37.76},
    }


def _mock_reader(rows, *, calls=None):
    def reader(*, product, bbox, periods, gzds, limit):
        if calls is not None:
            calls.append({"product": product, "periods": list(periods), "gzds": list(gzds), "limit": limit})
        return iter(rows)

    return reader


# --- partition helpers ------------------------------------------------------


def test_gzd_partitions_cover_bbox():
    gzds = gzd_partitions(SF_BBOX)
    assert "10S" in gzds


def test_gzd_partitions_span_multiple_zones_and_bands():
    # A bbox crossing the zone 10/11 boundary (-120 lon) and two lat bands.
    gzds = gzd_partitions((-120.5, 39.5, -119.5, 40.5))
    assert any(g.startswith("10") for g in gzds)
    assert any(g.startswith("11") for g in gzds)


@pytest.mark.parametrize("bbox", [DOWNTOWN_DENVER_BBOX, CITY_PARK_BBOX])
def test_gzd_partitions_include_adjacent_band_near_edge(bbox):
    # 39.74-39.76°N is in band S (32-40°N), but its scenes are band-T tiles
    # that reach 39.619°N, so band T must be scanned too.
    assert set(gzd_partitions(bbox)) == {"13S", "13T"}


def test_gzd_partitions_far_from_edge_unchanged():
    # 37.74 - 1 and 37.80 + 1 are both in band S: no adjacent band is added.
    assert gzd_partitions(SF_BBOX) == ["10S"]


def test_gzd_partitions_clamp_at_dataset_latitude_limits():
    # Padding never walks past the MGRS bands (C at -80°, X up to 84°).
    assert gzd_partitions((10.0, -79.9, 10.1, -79.8)) == ["32C"]
    assert gzd_partitions((15.0, 83.5, 15.1, 83.6)) == ["33X"]


def test_geohash_l2_partitions_lakewood_is_9x():
    # Cell "9x" spans lon -112.5..-101.25 and lat 39.375..45.
    assert geohash_l2_partitions(LAKEWOOD_BBOX) == ["9x"]
    assert geohash_l2_partitions(DOWNTOWN_DENVER_BBOX) == ["9x"]


def test_geohash_l2_partitions_straddle_gives_two():
    # Straddling the 39.375°N row edge.
    assert geohash_l2_partitions((-105.0, 39.30, -104.9, 39.45)) == ["9w", "9x"]
    # Straddling the -101.25°E column edge.
    assert geohash_l2_partitions((-101.3, 40.0, -101.2, 40.1)) == ["9x", "9z"]


def test_geohash_l2_partitions_wide_box_gets_every_cell_between_corners():
    # 23° of longitude spans three 11.25° columns, not just the two corners'.
    cells = geohash_l2_partitions((-123.0, 40.0, -100.0, 41.0))
    assert cells == ["9r", "9x", "9z"]


def test_geohash_l2_partitions_pad_includes_neighbor_near_edge():
    # Chips are filed under the cell of their centroid, so a chip in "9w" can
    # reach about 1.3 km north of 39.375°N. A box 1 km north of that edge must
    # also scan "9w"; a box well inside the cell must not.
    assert geohash_l2_partitions((-105.0, 39.384, -104.99, 39.39)) == ["9w", "9x"]
    assert geohash_l2_partitions((-105.0, 39.50, -104.99, 39.51)) == ["9x"]


def test_geohash_l2_partitions_clamp_at_world_edges():
    assert geohash_l2_partitions((179.9, 89.9, 180.0, 90.0)) == ["zz"]
    assert geohash_l2_partitions((-180.0, -90.0, -179.9, -89.9)) == ["00"]


def test_partition_paths_aggregated_use_geohash_layout():
    paths = S3ParquetEmbeddingReader()._partition_paths(
        "aggregated", [(2024, 6)], [], ["9x"]
    )
    assert paths == [
        "us-west-2.opendata.source.coop/clay/lgnd-clay-v1-5-sentinel-2-l2a/"
        "aggregated/geohash_l2=9x/year=2024/month=06/"
    ]


def test_partition_paths_scene_unchanged():
    paths = S3ParquetEmbeddingReader()._partition_paths(
        "scene", [(2024, 6), (2025, 6)], ["13S", "13T"]
    )
    root = "us-west-2.opendata.source.coop/clay/lgnd-clay-v1-5-sentinel-2-l2a/scene"
    assert paths == [
        root + "/gzd=13S/year=2024/month=06/",
        root + "/gzd=13T/year=2024/month=06/",
        root + "/gzd=13S/year=2025/month=06/",
        root + "/gzd=13T/year=2025/month=06/",
    ]


def test_periods_in_range_filters_to_available():
    assert periods_in_range("2024-01-01", "2024-12-31") == [(2024, 6)]
    assert periods_in_range(None, None) == list(AVAILABLE_PERIODS)
    # A range with no published data yields nothing.
    assert periods_in_range("2023-01-01", "2023-12-31") == []


def test_periods_in_range_rejects_start_after_end():
    with pytest.raises(ValidationError) as exc:
        periods_in_range("2025-06-01", "2024-06-01")
    assert exc.value.category is ErrorCategory.VALIDATION


# --- lookup_embeddings: records + bounding ---------------------------------


def test_lookup_builds_clay_records():
    records = lookup_embeddings(bbox=SF_BBOX, reader=_mock_reader([_row(1), _row(2)]))
    assert all(isinstance(r, EmbeddingRecord) for r in records)
    assert [r.id for r in records] == ["chip-1", "chip-2"]
    r = records[0]
    assert r.model == CLAY_V15_MODEL_NAME
    assert r.dimension == CLAY_V15_DIMENSION
    assert len(r.vector) == CLAY_V15_DIMENSION
    assert r.metadata.source_asset == "S2_item_1"
    assert r.metadata.bbox == (-122.44, 37.75, -122.43, 37.76)


def test_lookup_enforces_limit():
    rows = [_row(i) for i in range(100)]
    records = lookup_embeddings(bbox=SF_BBOX, limit=5, reader=_mock_reader(rows))
    assert len(records) == 5


def test_lookup_scene_product_passes_gzds_to_reader():
    calls: list = []
    lookup_embeddings(
        bbox=SF_BBOX, product="scene", reader=_mock_reader([_row(1)], calls=calls)
    )
    assert calls and "10S" in calls[0]["gzds"]


def test_lookup_aggregated_product_passes_no_gzds():
    calls: list = []
    lookup_embeddings(
        bbox=SF_BBOX, product="aggregated", reader=_mock_reader([_row(1)], calls=calls)
    )
    assert calls and calls[0]["gzds"] == []


def test_lookup_out_of_range_returns_empty_without_calling_reader():
    calls: list = []
    records = lookup_embeddings(
        bbox=SF_BBOX,
        start="2023-01-01",
        end="2023-12-31",
        reader=_mock_reader([_row(1)], calls=calls),
    )
    assert records == []
    assert calls == []  # no period in range -> reader never invoked


# --- lookup_embeddings: validation -----------------------------------------


def test_lookup_rejects_unknown_product():
    with pytest.raises(ValidationError) as exc:
        lookup_embeddings(bbox=SF_BBOX, product="bogus", reader=_mock_reader([]))
    assert exc.value.category is ErrorCategory.VALIDATION


def test_lookup_rejects_nonpositive_limit():
    with pytest.raises(ValidationError):
        lookup_embeddings(bbox=SF_BBOX, limit=0, reader=_mock_reader([]))


@pytest.mark.parametrize(
    "bad_bbox",
    [
        (-122.45, 37.74, -122.39),          # too few ordinates
        (200.0, 37.0, 201.0, 38.0),         # longitude out of range
        (-122.45, 37.80, -122.39, 37.74),   # inverted latitude
    ],
)
def test_lookup_rejects_malformed_bbox(bad_bbox):
    with pytest.raises(ValidationError) as exc:
        lookup_embeddings(bbox=bad_bbox, reader=_mock_reader([]))
    assert exc.value.category is ErrorCategory.VALIDATION


def test_lookup_rejects_oversized_bbox():
    # A 20x20 degree box is far larger than the 2,500 km² default cap.
    with pytest.raises(ValidationError) as exc:
        lookup_embeddings(bbox=(-10.0, 0.0, 10.0, 20.0), reader=_mock_reader([]))
    assert exc.value.category is ErrorCategory.VALIDATION
    assert exc.value.detail["parameter"] == "bbox"


# --- server tool ------------------------------------------------------------


@pytest.mark.asyncio
async def test_server_registers_lookup_embeddings_tool():
    from geo_foundation_models.server import GeoFoundationModelsServer

    server = GeoFoundationModelsServer(embedding_reader=_mock_reader([_row(1), _row(2)]))
    assert "lookup_embeddings" in server.tool_names()
    records = await server.lookup_embeddings(bbox=SF_BBOX, limit=10)
    assert len(records) == 2
    assert records[0].model == CLAY_V15_MODEL_NAME


def test_lookup_description_has_no_coverage_gap_claim():
    from geo_foundation_models.server import GeoFoundationModelsServer

    raw = GeoFoundationModelsServer().get_tool("lookup_embeddings").description
    description = " ".join(raw.split())
    # Coverage is stated as periods, and the cost of a lookup is stated...
    assert "June 2024" in description
    assert "minutes" in description
    assert "GiB" in description
    # ...the partition rules are described...
    assert "geohash" in description
    assert "adjacent latitude band" in description
    # ...and no place is claimed to be missing from the dataset.
    assert "no records for Downtown" not in description
    assert "coverage gap" not in description.lower()


# --- opt-in live smoke (skipped unless RUN_LIVE_CLAY=1) --------------------


@pytest.mark.skipif(
    os.environ.get("RUN_LIVE_CLAY") != "1",
    reason="set RUN_LIVE_CLAY=1 to read real records from the open S3 dataset",
)
def test_live_lookup_returns_real_records():
    # Restrict to a single published period to minimize the data scanned.
    records = lookup_embeddings(
        bbox=SF_BBOX,
        product="scene",
        start="2024-06-01",
        end="2024-06-30",
        limit=2,
    )
    assert 1 <= len(records) <= 2
    assert all(r.dimension == CLAY_V15_DIMENSION for r in records)
    assert all(len(r.vector) == CLAY_V15_DIMENSION for r in records)


@pytest.mark.skipif(
    os.environ.get("RUN_LIVE_CLAY") != "1",
    reason="set RUN_LIVE_CLAY=1 to read real records from the open S3 dataset",
)
def test_live_lookup_aggregated_lakewood():
    # The default product reads aggregated/geohash_l2=9x/year=2024/month=06/.
    # One ~330 MiB file: expect tens of seconds and ~1.8 GiB RSS off-region.
    records = lookup_embeddings(
        bbox=LAKEWOOD_BBOX,
        product="aggregated",
        start="2024-06-01",
        end="2024-06-30",
        limit=3,
    )
    print(
        "aggregated lakewood:",
        len(records),
        [(r.id, r.metadata.source_asset, r.dimension) for r in records],
    )
    assert 1 <= len(records) <= 3
    assert all(r.model == CLAY_V15_MODEL_NAME for r in records)
    assert all(r.dimension == CLAY_V15_DIMENSION for r in records)
    assert all(len(r.vector) == CLAY_V15_DIMENSION for r in records)


@pytest.mark.skipif(
    os.environ.get("RUN_LIVE_CLAY") != "1",
    reason="set RUN_LIVE_CLAY=1 to read real records from the open S3 dataset",
)
def test_live_lookup_scene_downtown_denver_band_t():
    # Downtown Denver is in band S, but its scenes are band-T tiles (13TDE,
    # 13TEE) filed under scene/gzd=13T/.
    records = lookup_embeddings(
        bbox=DOWNTOWN_DENVER_BBOX,
        product="scene",
        start="2024-06-01",
        end="2024-06-30",
        limit=2,
    )
    print(
        "scene downtown denver:",
        len(records),
        [(r.id, r.metadata.source_asset, r.dimension) for r in records],
    )
    assert 1 <= len(records) <= 2
    assert all("13T" in (r.metadata.source_asset or "") for r in records)
    assert all(r.dimension == CLAY_V15_DIMENSION for r in records)
