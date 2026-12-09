"""The default Clay reader against a local GeoParquet mirror (no network).

:class:`S3ParquetEmbeddingReader` takes an injectable ``pyarrow.fs``
filesystem, so these tests lay out a miniature copy of the open dataset's hive
partitions under ``tmp_path`` and read it with ``LocalFileSystem``. They pin the
partition layout the reader uses (``aggregated/geohash_l2=XX/...`` and
``scene/gzd=NNX/...``), the band-edge GZD fix, and that a missing prefix or a
listing failure is never mistaken for "no embeddings here".
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

import pyarrow as pa
import pyarrow.fs as pafs
import pyarrow.parquet as pq
import pytest

from geo_common.errors import ErrorCategory, UpstreamError

import geo_foundation_models.clay_embeddings as clay_module
from geo_foundation_models.clay_embeddings import (
    CLAY_V15_DIMENSION,
    CLAY_V15_MODEL_NAME,
    S3ParquetEmbeddingReader,
    lookup_embeddings,
)

_PREFIX = "clay/lgnd"

LAKEWOOD_BBOX = (-105.10, 39.70, -105.08, 39.72)
DOWNTOWN_DENVER_BBOX = (-105.00, 39.74, -104.98, 39.76)
ATLANTIC_BBOX = (-30.1, 10.0, -30.0, 10.1)

_SCHEMA = pa.schema(
    [
        ("chips_id", pa.string()),
        ("cell_id", pa.string()),
        ("stac_item_id", pa.string()),
        ("collection", pa.string()),
        ("datetime", pa.timestamp("us", tz="UTC")),
        ("embedding", pa.list_(pa.float32())),
        (
            "bbox",
            pa.struct(
                [
                    ("xmin", pa.float64()),
                    ("ymin", pa.float64()),
                    ("xmax", pa.float64()),
                    ("ymax", pa.float64()),
                ]
            ),
        ),
    ]
)


def _chip(chip_id: str, item: str, bbox) -> dict:
    xmin, ymin, xmax, ymax = bbox
    return {
        "chips_id": chip_id,
        "cell_id": "cell-" + chip_id,
        "stac_item_id": item,
        "collection": "sentinel-2-l2a",
        "datetime": datetime(2024, 6, 6, 17, 50, tzinfo=timezone.utc),
        "embedding": [0.5] * CLAY_V15_DIMENSION,
        "bbox": {"xmin": xmin, "ymin": ymin, "xmax": xmax, "ymax": ymax},
    }


def _write_partition(root: Path, relative: str, chips: List[dict]) -> Path:
    directory = root / _PREFIX / relative
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "data_0.parquet"
    pq.write_table(pa.Table.from_pylist(chips, schema=_SCHEMA), path)
    return path


def _reader(root: Path, filesystem: Optional[pafs.FileSystem] = None):
    return S3ParquetEmbeddingReader(
        bucket=str(root),
        prefix=_PREFIX,
        filesystem=filesystem if filesystem is not None else pafs.LocalFileSystem(),
    )


# --- issue 7: the aggregated product reads geohash_l2 partitions -------------


def test_aggregated_lookup_reads_geohash_partition(tmp_path):
    _write_partition(
        tmp_path,
        "aggregated/geohash_l2=9x/year=2024/month=06",
        [
            _chip("lakewood", "S2B_13TDE_20240629_0_L2A", (-105.095, 39.705, -105.085, 39.715)),
            _chip("far-away", "S2B_13TDE_20240629_0_L2A", (-110.0, 42.0, -109.97, 42.02)),
        ],
    )
    records = lookup_embeddings(
        bbox=LAKEWOOD_BBOX,
        product="aggregated",
        start="2024-06",
        end="2024-06",
        reader=_reader(tmp_path),
    )
    assert [r.id for r in records] == ["lakewood"]
    record = records[0]
    assert record.model == CLAY_V15_MODEL_NAME
    assert record.dimension == CLAY_V15_DIMENSION
    assert record.metadata.source_asset == "S2B_13TDE_20240629_0_L2A"


# --- report defect 7: band-T chips south of 40°N -----------------------------


def test_scene_lookup_finds_band_t_chip_south_of_40n(tmp_path):
    # Downtown Denver (39.74-39.76°N) is in band S, but its chips are filed
    # under gzd=13T; band S has data elsewhere but nothing overlapping.
    _write_partition(
        tmp_path,
        "scene/gzd=13T/year=2024/month=06",
        [_chip("downtown", "S2B_13TDE_20240606_0_L2A", (-104.995, 39.745, -104.985, 39.755))],
    )
    _write_partition(
        tmp_path,
        "scene/gzd=13S/year=2024/month=06",
        [_chip("lakewood", "S2B_13SDD_20240606_0_L2A", (-105.095, 39.705, -105.085, 39.715))],
    )
    records = lookup_embeddings(
        bbox=DOWNTOWN_DENVER_BBOX,
        product="scene",
        start="2024-06",
        end="2024-06",
        reader=_reader(tmp_path),
    )
    assert [r.id for r in records] == ["downtown"]
    assert "13T" in records[0].metadata.source_asset


# --- report defect 8: missing prefixes and listing errors --------------------


def test_old_period_root_layout_raises_upstream_error(tmp_path):
    # The layout the pre-fix reader assumed: no geohash_l2= level.
    _write_partition(
        tmp_path,
        "aggregated/year=2024/month=06",
        [_chip("lakewood", "S2B", (-105.095, 39.705, -105.085, 39.715))],
    )
    with pytest.raises(UpstreamError) as exc:
        lookup_embeddings(
            bbox=LAKEWOOD_BBOX,
            product="aggregated",
            start="2024-06",
            end="2024-06",
            reader=_reader(tmp_path),
        )
    assert exc.value.category is ErrorCategory.UPSTREAM
    message = str(exc.value)
    assert "geohash_l2=" in message
    assert "year=2024" in message  # names what it found instead
    assert exc.value.detail["expected"] == "geohash_l2="


def test_missing_product_root_raises_upstream_error(tmp_path):
    (tmp_path / _PREFIX / "aggregated").mkdir(parents=True)
    with pytest.raises(UpstreamError) as exc:
        lookup_embeddings(
            bbox=DOWNTOWN_DENVER_BBOX,
            product="scene",
            start="2024-06",
            end="2024-06",
            reader=_reader(tmp_path),
        )
    assert "gzd=" in str(exc.value)
    assert "does not exist" in str(exc.value)


def test_layout_ok_but_no_data_returns_empty(tmp_path):
    # geohash_l2 partitions exist, but none for the Atlantic bbox's cell: a
    # legitimate empty result, not an error.
    _write_partition(
        tmp_path,
        "aggregated/geohash_l2=9x/year=2024/month=06",
        [_chip("lakewood", "S2B", (-105.095, 39.705, -105.085, 39.715))],
    )
    records = lookup_embeddings(
        bbox=ATLANTIC_BBOX,
        product="aggregated",
        start="2024-06",
        end="2024-06",
        reader=_reader(tmp_path),
    )
    assert records == []


def test_scene_layout_ok_but_band_missing_returns_empty(tmp_path):
    # Only band S exists for zone 13; the missing gzd=13T prefix is skipped and
    # band S has no overlapping chip, so the result is empty with no error.
    _write_partition(
        tmp_path,
        "scene/gzd=13S/year=2024/month=06",
        [_chip("lakewood", "S2B", (-105.095, 39.705, -105.085, 39.715))],
    )
    records = lookup_embeddings(
        bbox=DOWNTOWN_DENVER_BBOX,
        product="scene",
        start="2024-06",
        end="2024-06",
        reader=_reader(tmp_path),
    )
    assert records == []


class _DeniedFileSystem:
    """A filesystem stub whose every listing fails like an S3 access denial."""

    def get_file_info(self, _path):
        raise OSError("AWS Error ACCESS_DENIED during HeadObject operation")


def test_non_notfound_listing_error_raises(tmp_path):
    with pytest.raises(UpstreamError) as exc:
        lookup_embeddings(
            bbox=LAKEWOOD_BBOX,
            product="aggregated",
            start="2024-06",
            end="2024-06",
            reader=_reader(tmp_path, filesystem=_DeniedFileSystem()),
        )
    assert exc.value.category is ErrorCategory.UPSTREAM
    assert "ACCESS_DENIED" in str(exc.value)
    assert "geohash_l2=9x" in exc.value.detail["path"]


class _UnreadableFileSystem:
    """Lists like the local mirror, but every file read fails mid-request."""

    def __init__(self) -> None:
        self._local = pafs.LocalFileSystem()

    def get_file_info(self, path):
        return self._local.get_file_info(path)

    def open_input_file(self, _path):
        raise OSError("AWS Error NETWORK_CONNECTION during GetObject operation")


def test_read_error_raises_upstream_error(tmp_path):
    _write_partition(
        tmp_path,
        "aggregated/geohash_l2=9x/year=2024/month=06",
        [_chip("lakewood", "S2B", (-105.095, 39.705, -105.085, 39.715))],
    )
    with pytest.raises(UpstreamError) as exc:
        lookup_embeddings(
            bbox=LAKEWOOD_BBOX,
            product="aggregated",
            start="2024-06",
            end="2024-06",
            reader=_reader(tmp_path, filesystem=_UnreadableFileSystem()),
        )
    assert "NETWORK_CONNECTION" in str(exc.value)
    assert exc.value.detail["path"].endswith("data_0.parquet")


# --- security review 17-F2 / 17-F4 / 17-F5: bounded, wrapped reads ----------

_LAKEWOOD_CHIP = (-105.095, 39.705, -105.085, 39.715)
_FAR_CHIP = (-110.0, 42.0, -109.97, 42.02)
_AGG_9X = "aggregated/geohash_l2=9x/year=2024/month=06"


def _lookup_lakewood(root: Path, limit: int = 50):
    return lookup_embeddings(
        bbox=LAKEWOOD_BBOX,
        product="aggregated",
        start="2024-06",
        end="2024-06",
        limit=limit,
        reader=_reader(root),
    )


def test_file_over_row_cap_raises_before_decoding(tmp_path, monkeypatch):
    _write_partition(
        tmp_path,
        _AGG_9X,
        [_chip("c%d" % i, "S2B", _LAKEWOOD_CHIP) for i in range(3)],
    )
    monkeypatch.setattr(clay_module, "MAX_PARQUET_ROWS", 2)
    with pytest.raises(UpstreamError) as exc:
        _lookup_lakewood(tmp_path)
    assert "3 rows" in str(exc.value)
    assert exc.value.detail["max_rows"] == 2


def test_file_over_size_cap_raises_before_opening(tmp_path, monkeypatch):
    _write_partition(tmp_path, _AGG_9X, [_chip("lakewood", "S2B", _LAKEWOOD_CHIP)])
    monkeypatch.setattr(clay_module, "MAX_PARQUET_FILE_BYTES", 100)

    opened: List[str] = []
    local = pafs.LocalFileSystem()

    class _Recording:
        def get_file_info(self, path):
            return local.get_file_info(path)

        def open_input_file(self, path):
            opened.append(path)
            return local.open_input_file(path)

    with pytest.raises(UpstreamError) as exc:
        lookup_embeddings(
            bbox=LAKEWOOD_BBOX,
            product="aggregated",
            start="2024-06",
            end="2024-06",
            reader=_reader(tmp_path, filesystem=_Recording()),
        )
    assert "over the reader's limit of 100 bytes" in str(exc.value)
    assert exc.value.detail["max_bytes"] == 100
    assert opened == []


def test_embedding_of_wrong_length_raises(tmp_path):
    chip = _chip("short", "S2B", _LAKEWOOD_CHIP)
    chip["embedding"] = [0.5, 0.5, 0.5]
    _write_partition(tmp_path, _AGG_9X, [chip])
    with pytest.raises(UpstreamError) as exc:
        _lookup_lakewood(tmp_path)
    assert "length 3" in str(exc.value)
    assert exc.value.detail["length"] == 3


def test_oversized_embeddings_refused_from_footer_counts(tmp_path):
    # One row whose embedding is twice as long: the row group's footer value
    # count exceeds 1024 per row, so the embedding column is never decoded.
    chip = _chip("long", "S2B", _LAKEWOOD_CHIP)
    chip["embedding"] = [0.5] * (2 * CLAY_V15_DIMENSION)
    _write_partition(tmp_path, _AGG_9X, [chip])
    with pytest.raises(UpstreamError) as exc:
        _lookup_lakewood(tmp_path)
    assert "more than 1024 per row" in str(exc.value)
    assert exc.value.detail["row_group"] == 0


def test_reader_streams_batches_and_stops_at_limit(tmp_path, monkeypatch):
    chips = [
        _chip("in-0", "S2B", _LAKEWOOD_CHIP),
        _chip("out-1", "S2B", _FAR_CHIP),
        _chip("in-2", "S2B", _LAKEWOOD_CHIP),
        _chip("in-3", "S2B", _LAKEWOOD_CHIP),
        _chip("in-4", "S2B", _LAKEWOOD_CHIP),
    ]
    directory = tmp_path / _PREFIX / _AGG_9X
    directory.mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist(chips, schema=_SCHEMA),
        directory / "data_0.parquet",
        row_group_size=2,
    )
    assert pq.ParquetFile(directory / "data_0.parquet").metadata.num_row_groups == 3
    monkeypatch.setattr(clay_module, "READ_BATCH_ROWS", 1)

    all_records = _lookup_lakewood(tmp_path)
    assert [r.id for r in all_records] == ["in-0", "in-2", "in-3", "in-4"]
    assert all(r.dimension == CLAY_V15_DIMENSION for r in all_records)

    limited = _lookup_lakewood(tmp_path, limit=2)
    assert [r.id for r in limited] == ["in-0", "in-2"]


def test_corrupt_parquet_raises_upstream_error(tmp_path):
    directory = tmp_path / _PREFIX / _AGG_9X
    directory.mkdir(parents=True)
    # 36 bytes whose footer claims a 1.9 GB metadata block (pyarrow raises
    # ArrowInvalid, which is not an OSError).
    (directory / "data_0.parquet").write_bytes(
        b"PAR1" + b"\x00" * 24 + (1919251567).to_bytes(4, "little") + b"PAR1"
    )
    with pytest.raises(UpstreamError) as exc:
        _lookup_lakewood(tmp_path)
    assert exc.value.category is ErrorCategory.UPSTREAM
    assert "could not read" in str(exc.value)
    assert exc.value.detail["path"].endswith("data_0.parquet")


def test_layout_error_sanitizes_and_truncates_names(tmp_path):
    root = tmp_path / _PREFIX / "aggregated"
    root.mkdir(parents=True)
    hostile = "\x1b[31m" + "A" * 200
    (root / hostile).mkdir()
    with pytest.raises(UpstreamError) as exc:
        _lookup_lakewood(tmp_path)
    message = str(exc.value)
    assert "\x1b" not in message
    assert "A" * 65 not in message
    (found,) = exc.value.detail["found"]
    assert len(found) == 64
    assert found.startswith("?[31m")
    assert found.endswith("...")
    assert found in message


_HOSTILE_FILE = "\x1b[31m\u202e" + "B" * 200 + ".parquet"


def _write_hostile(tmp_path: Path, kind: str) -> None:
    directory = tmp_path / _PREFIX / _AGG_9X
    directory.mkdir(parents=True)
    path = directory / _HOSTILE_FILE
    if kind == "corrupt":
        path.write_bytes(
            b"PAR1" + b"\x00" * 24 + (1919251567).to_bytes(4, "little") + b"PAR1"
        )
    else:
        chips = [_chip("c%d" % i, "S2B", _LAKEWOOD_CHIP) for i in range(3)]
        pq.write_table(pa.Table.from_pylist(chips, schema=_SCHEMA), path)


@pytest.mark.parametrize("kind", ["corrupt", "row-cap"])
def test_per_file_errors_sanitize_and_truncate_the_file_name(
    tmp_path, monkeypatch, kind
):
    """Review R-2: a listed object key is quoted like a layout name (17-F4)."""
    _write_hostile(tmp_path, kind)
    monkeypatch.setattr(clay_module, "MAX_PARQUET_ROWS", 2)
    with pytest.raises(UpstreamError) as exc:
        _lookup_lakewood(tmp_path)
    message = str(exc.value)
    assert "\x1b" not in message
    assert "\u202e" not in message
    assert "B" * 126 not in message
    assert ("/%s/?[31m?B" % _AGG_9X) in message
    assert "?[31m?" + "B" * 119 + "..." in message  # 128 characters
    assert exc.value.detail["path"].endswith(_HOSTILE_FILE)
