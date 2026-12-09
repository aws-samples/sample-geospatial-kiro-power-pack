"""Per-call bounds on ``lookup_embeddings`` (security review 17-F3).

``limit`` has a hard maximum, a bbox may touch at most
``MAX_LOOKUP_PARTITIONS`` spatial partitions, and both are refused before the
reader is called. The server runs the blocking lookup in a worker thread so a
long read does not stall other tool calls. No network: every reader here is
injected.
"""

from __future__ import annotations

import asyncio
import time
from typing import List

import pytest

from geo_common.errors import ErrorCategory, ValidationError

from geo_foundation_models.clay_embeddings import (
    CLAY_V15_DIMENSION,
    MAX_LOOKUP_LIMIT,
    MAX_LOOKUP_PARTITIONS,
    lookup_embeddings,
)
from geo_foundation_models.server import GeoFoundationModelsServer

LAKEWOOD_BBOX = (-105.10, 39.70, -105.08, 39.72)
GLOBAL_STRIP_BBOX = (-180.0, 39.7, 180.0, 39.7001)


def _row(i: int) -> dict:
    return {
        "chips_id": "chip-%d" % i,
        "cell_id": "cell-%d" % i,
        "stac_item_id": "S2B_13TDE_20240629_0_L2A",
        "collection": "sentinel-2-l2a",
        "datetime": "2024-06-29T17:50:00Z",
        "embedding": [0.0] * CLAY_V15_DIMENSION,
        "bbox": {"xmin": -105.095, "ymin": 39.705, "xmax": -105.085, "ymax": 39.715},
    }


class _Reader:
    def __init__(self, rows: int = 1) -> None:
        self.calls: List[dict] = []
        self._rows = rows

    def __call__(self, *, product, bbox, periods, gzds, limit):
        self.calls.append({"product": product, "gzds": list(gzds), "limit": limit})
        return [_row(i) for i in range(self._rows)]


def test_limit_above_maximum_is_refused_before_reading():
    reader = _Reader()
    with pytest.raises(ValidationError) as exc:
        lookup_embeddings(bbox=LAKEWOOD_BBOX, limit=MAX_LOOKUP_LIMIT + 1, reader=reader)
    assert exc.value.category is ErrorCategory.VALIDATION
    assert "at most 500" in str(exc.value)
    assert exc.value.detail == {"parameter": "limit", "value": 501, "max": 500}
    assert reader.calls == []


def test_limit_at_maximum_is_accepted():
    reader = _Reader(rows=3)
    records = lookup_embeddings(bbox=LAKEWOOD_BBOX, limit=MAX_LOOKUP_LIMIT, reader=reader)
    assert len(records) == 3
    assert reader.calls[0]["limit"] == 500


def test_global_strip_is_refused_before_reading():
    reader = _Reader()
    with pytest.raises(ValidationError) as exc:
        lookup_embeddings(bbox=GLOBAL_STRIP_BBOX, product="aggregated", reader=reader)
    message = str(exc.value)
    assert "32 geohash_l2 cells" in message
    assert "at most 4" in message
    assert exc.value.detail == {
        "parameter": "bbox",
        "partitions": 32,
        "max": MAX_LOOKUP_PARTITIONS,
    }
    assert reader.calls == []


def test_global_strip_scene_is_refused_before_reading():
    # (-179.9 .. 179.9) rather than (-180 .. 180): gzd_partitions maps
    # longitude 180 to zone 1, so the full-width box collapses to one zone.
    reader = _Reader()
    with pytest.raises(ValidationError) as exc:
        lookup_embeddings(
            bbox=(-179.9, 39.7, 179.9, 39.7001), product="scene", reader=reader
        )
    assert "120 MGRS grid zones" in str(exc.value)
    assert exc.value.detail["partitions"] == 120
    assert reader.calls == []


@pytest.mark.parametrize("product", ["aggregated", "scene"])
def test_lakewood_still_reaches_the_reader(product):
    reader = _Reader()
    records = lookup_embeddings(bbox=LAKEWOOD_BBOX, product=product, reader=reader)
    assert len(records) == 1
    assert len(reader.calls) == 1


def test_out_of_range_period_with_global_strip_still_returns_empty():
    reader = _Reader()
    records = lookup_embeddings(
        bbox=GLOBAL_STRIP_BBOX, start="2026-01", end="2026-12", reader=reader
    )
    assert records == []
    assert reader.calls == []


async def test_server_lookup_runs_off_the_event_loop():
    def blocking_reader(*, product, bbox, periods, gzds, limit):
        time.sleep(0.2)
        return [_row(0)]

    server = GeoFoundationModelsServer(embedding_reader=blocking_reader)
    ticks: List[float] = []

    async def ticker():
        for _ in range(5):
            ticks.append(time.monotonic())
            await asyncio.sleep(0.01)

    started = time.monotonic()
    lookup = asyncio.create_task(server.lookup_embeddings(bbox=LAKEWOOD_BBOX))
    await ticker()
    # The ticker finished while the reader was still sleeping, so the
    # lookup did not hold the event loop.
    assert ticks[-1] - started < 0.15
    assert not lookup.done()
    records = await lookup
    assert [r.id for r in records] == ["chip-0"]
