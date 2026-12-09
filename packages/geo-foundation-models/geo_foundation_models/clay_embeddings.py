"""Retrieval of precomputed open Clay v1.5 embeddings (LGND / Source Cooperative).

This module adds a *lookup* counterpart to :mod:`geo_foundation_models.embedding`'s
*compute* path: instead of embedding a tile locally, it retrieves published
**Clay v1.5** embeddings for a bounding box from the open, credential-free
``LGND Clay v1.5 Sentinel-2`` dataset hosted on Source Cooperative's public S3
mirror (Registry of Open Data on AWS, CC-BY 4.0).

Dataset facts (confirmed against the bucket):

* Bucket ``us-west-2.opendata.source.coop`` (region ``us-west-2``), prefix
  ``clay/lgnd-clay-v1-5-sentinel-2-l2a/``, **anonymous** read (no credentials,
  no requester-pays).
* Each embedding is a **1024-dimensional** ``float32`` Clay v1.5 vector for a
  2,560 m MajorTOM grid cell.
* Two products, both hive-partitioned GeoParquet 1.1:
  * ``scene`` - per Sentinel-2 scene, partitioned by the MGRS Grid Zone
    Designator of the scene's tile (``gzd=13T/year=2024/month=06/``). Tiles
    overlap latitude-band edges, so :func:`gzd_partitions` includes the
    adjacent band near an edge.
  * ``aggregated`` - one representative embedding per MajorTOM cell per month,
    partitioned by the 2-character geohash of the cell
    (``geohash_l2=9x/year=2024/month=06/``); :func:`geohash_l2_partitions`
    picks the cells a bbox can touch.
* Columns: ``chips_id``, ``cell_id``, ``rasters_id``, ``stac_item_id``,
  ``collection``, ``datetime`` (timestamp), ``embedding`` (list[float32]),
  ``bbox`` (struct ``xmin/ymin/xmax/ymax``), ``geometry`` (WKB polygon).
* Coverage: two time steps, June 2024 and June 2025.

These retrieved embeddings are **real Clay v1.5** (1024-d) and are distinct from
the local ``embed_tile`` path's ``Clay`` model (a 768-d, Clay-v1-style
*deterministic stub* in :data:`geo_foundation_models.embedding.DEFAULT_MODELS`).
Different version, different backend, different vector space - do not compare a
retrieved vector with a locally computed one (e.g. via ``detect_change``).

Because the parquet partition files are large (100s of MB) and a bbox can match
many cells, retrieval is **bounded**: the bbox area is gated like
``vector_features`` (Req 7.12 spirit) and the number of returned embeddings is
capped (``limit``), so a single call never returns an oversized result.

**Latency note (measured against the live bucket):** spatial pruning is cheap -
reading only the ``bbox`` column to skip non-overlapping files takes a few
seconds. But each file is a single large ZSTD row group (about 70-185 MiB for
``scene``, about 330 MiB for ``aggregated``), so returning *any* embedding from
a matching file requires downloading that file's whole embedding column. From
outside ``us-west-2`` that can take tens of seconds to minutes and 1-2 GiB of
memory, well beyond a typical interactive MCP timeout. This reader is
therefore best run **in-region** (e.g. on AWS in ``us-west-2``) or as a
batch/ingest job that loads embeddings into a vector store
(``geo-embedding-search``); treat remote interactive calls as best-effort. The
selection/partition/bounding logic is unit-tested with a mock reader and with a
local GeoParquet mirror; the live S3 path is exercised by opt-in tests
(``RUN_LIVE_CLAY``).

The heavy S3/pyarrow I/O lives behind a pluggable ``reader`` callable so the
selection/partition/bounding logic is unit-testable without network access.
``pyarrow`` is a dependency of this package; the default
:class:`S3ParquetEmbeddingReader` still imports it lazily, only when a real
lookup runs, so importing this module stays cheap. A partition prefix that does
not exist is skipped, but other listing/read failures raise
:class:`~geo_common.errors.UpstreamError`, and so does a dataset whose partition
layout no longer matches what the reader expects.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from geo_common.errors import UpstreamError, ValidationError

from geo_foundation_models.models import EmbeddingMetadata, EmbeddingRecord

__all__ = [
    "CLAY_DATASET_BUCKET",
    "CLAY_DATASET_PREFIX",
    "CLAY_V15_DIMENSION",
    "CLAY_V15_MODEL_NAME",
    "AVAILABLE_PERIODS",
    "DEFAULT_LOOKUP_LIMIT",
    "DEFAULT_MAX_LOOKUP_AREA_KM2",
    "available_periods",
    "geohash_l2_partitions",
    "gzd_partitions",
    "periods_in_range",
    "EmbeddingRow",
    "EmbeddingReader",
    "lookup_embeddings",
]

#: Open Data bucket + prefix for the LGND Clay v1.5 Sentinel-2 dataset.
CLAY_DATASET_BUCKET = "us-west-2.opendata.source.coop"
CLAY_DATASET_REGION = "us-west-2"
CLAY_DATASET_PREFIX = "clay/lgnd-clay-v1-5-sentinel-2-l2a"

#: Clay v1.5 embedding width and the model label reported on retrieved records.
CLAY_V15_DIMENSION = 1024
CLAY_V15_MODEL_NAME = "Clay-v1.5"

#: (year, month) partitions the dataset currently publishes.
AVAILABLE_PERIODS: Tuple[Tuple[int, int], ...] = ((2024, 6), (2025, 6))


def available_periods() -> List[str]:
    """Return the published Clay v1.5 periods as ``"YYYY-MM"`` strings.

    Lets an agent discover that the real-embedding lookup path only covers these
    months (so a before/after outside them — e.g. 2026 — is unusable) instead of
    finding out via an empty ``lookup_embeddings`` result.
    """
    return [f"{year:04d}-{month:02d}" for (year, month) in AVAILABLE_PERIODS]

#: Default cap on the number of embeddings a single lookup returns. Each record
#: carries a 1024-float vector, so the cap keeps the response small enough for a
#: calling agent to consume.
DEFAULT_LOOKUP_LIMIT = 50

#: Default cap on the bbox area (km²) accepted for a lookup. A 2,560 m MajorTOM
#: grid means a large bbox matches an enormous number of cells; this bounds the
#: amount of cloud data scanned, mirroring the ``vector_features`` area gate.
DEFAULT_MAX_LOOKUP_AREA_KM2 = 2500.0

_SOURCE = "geo-foundation-models"

#: MGRS latitude band letters from -80° to +84° (8° bands, final band X is 12°).
_LAT_BANDS = "CDEFGHJKLMNPQRSTUVWX"

#: Latitude padding (degrees) applied before picking MGRS latitude bands. The
#: ``scene`` product is partitioned by the GZD of each scene's Sentinel-2 tile,
#: and a tile (109.8 km, about 0.99° of latitude) labeled with one band can
#: reach up to about 1° past that band's edge: band-T tiles of zone 13 reach
#: 39.619°N, 0.38° south of 40°N. Padding by 1° includes the adjacent band
#: near an edge and leaves bboxes far from an edge unchanged.
_GZD_LAT_MARGIN_DEG = 1.0

#: Geohash base32 alphabet and the size of a 2-character (``geohash_l2``) cell.
_GEOHASH_BASE32 = "0123456789bcdefghjkmnpqrstuvwxyz"
_GEOHASH_L2_LON_DEG = 11.25
_GEOHASH_L2_LAT_DEG = 5.625

#: Padding (km) applied before picking ``geohash_l2`` cells. The ``aggregated``
#: product files each 2,560 m MajorTOM chip under the geohash cell of the chip's
#: centroid, so a chip's bbox reaches up to half a chip (1.28 km) past its cell
#: edge (measured: chips in ``geohash_l2=9x`` reach 39.3664°N against the cell
#: edge at 39.375°N). One full chip width covers that with margin.
_GEOHASH_MARGIN_KM = 2.56

#: Kilometres per degree of latitude (and of longitude at the equator).
_KM_PER_DEG = 111.32

#: A single raw embedding row as produced by a reader (before it is turned into
#: an :class:`EmbeddingRecord`). Keys mirror the dataset columns.
EmbeddingRow = Dict[str, Any]

#: A reader fetches up to ``limit`` raw rows overlapping ``bbox`` from the given
#: product/partitions/periods. It receives the validated bbox and the partition
#: hints computed by :func:`lookup_embeddings` and returns an iterable of rows.
EmbeddingReader = Callable[..., Iterable[EmbeddingRow]]


def _lat_band(lat: float) -> str:
    """Return the MGRS latitude-band letter for ``lat`` (clamped to [-80, 84])."""
    lat = max(-80.0, min(83.9999, float(lat)))
    if lat >= 72.0:
        return "X"  # the final band spans 72..84
    index = int((lat + 80.0) // 8.0)
    index = max(0, min(len(_LAT_BANDS) - 1, index))
    return _LAT_BANDS[index]


def _utm_zone(lon: float) -> int:
    """Return the UTM zone number (1..60) for ``lon``."""
    lon = ((float(lon) + 180.0) % 360.0) - 180.0
    return int((lon + 180.0) // 6.0) % 60 + 1


def gzd_partitions(bbox: Sequence[float]) -> List[str]:
    """Candidate MGRS Grid Zone Designators (e.g. ``"10S"``) covering ``bbox``.

    Used to prune the ``scene`` product's ``gzd=`` hive partitions to only those
    the bbox can intersect, so a lookup never scans the global dataset. ``bbox``
    is ``(min_lon, min_lat, max_lon, max_lat)``.

    Scenes are partitioned by the GZD of their Sentinel-2 tile, and tiles
    overlap latitude-band boundaries by up to about 1°, so within 1° of a band
    edge the adjacent latitude band is included too (Downtown Denver at 39.75°N
    yields ``["13S", "13T"]``: its scenes are band-T tiles that reach south of
    40°N). Away from a band edge only the bbox's own band is returned.
    """
    min_lon, min_lat, max_lon, max_lat = bbox
    zones = sorted({_utm_zone(min_lon), _utm_zone(max_lon)})
    # Walk the zone range inclusively (handles a multi-zone bbox).
    z0, z1 = _utm_zone(min_lon), _utm_zone(max_lon)
    if z1 < z0:  # bbox straddles the antimeridian; keep it simple - both ends.
        zone_range = [z0, z1]
    else:
        zone_range = list(range(z0, z1 + 1))
    band0 = _lat_band(min_lat - _GZD_LAT_MARGIN_DEG)
    band1 = _lat_band(max_lat + _GZD_LAT_MARGIN_DEG)
    i0, i1 = _LAT_BANDS.index(band0), _LAT_BANDS.index(band1)
    bands = _LAT_BANDS[i0 : i1 + 1] if i1 >= i0 else band0 + band1
    return ["%d%s" % (z, b) for z in zone_range for b in bands]


def _geohash_l2(lon_idx: int, lat_idx: int) -> str:
    """Encode a level-2 geohash cell from its longitude/latitude cell indices.

    A 2-character geohash is 10 bits interleaved longitude-first: 5 longitude
    bits (32 columns of 11.25°) and 5 latitude bits (32 rows of 5.625°).
    """
    bits = 0
    for i in range(4, -1, -1):
        bits = (bits << 1) | ((lon_idx >> i) & 1)
        bits = (bits << 1) | ((lat_idx >> i) & 1)
    return _GEOHASH_BASE32[bits >> 5] + _GEOHASH_BASE32[bits & 0x1F]


def geohash_l2_partitions(bbox: Sequence[float]) -> List[str]:
    """Candidate 2-character geohash cells (e.g. ``"9x"``) covering ``bbox``.

    Used to prune the ``aggregated`` product's ``geohash_l2=`` hive partitions
    to only those the bbox can intersect. ``bbox`` is ``(min_lon, min_lat,
    max_lon, max_lat)`` with ``min_lon < max_lon`` (no antimeridian wrap). A
    level-2 cell is 11.25° of longitude by 5.625° of latitude, so a city-sized
    bbox touches one to four cells; every cell between the two corners is
    returned, sorted. Chips are filed under the cell of their centroid, so the
    bbox is padded by one MajorTOM chip (2.56 km) to include a neighboring cell
    whose edge chips can still overlap it.
    """
    import math

    min_lon, min_lat, max_lon, max_lat = (float(v) for v in bbox)
    lat_pad = _GEOHASH_MARGIN_KM / _KM_PER_DEG
    cos_lat = math.cos(math.radians(min(89.0, max(abs(min_lat), abs(max_lat)))))
    lon_pad = lat_pad / max(cos_lat, 0.01)

    def _index(value: float, origin: float, size: float) -> int:
        return max(0, min(31, int(math.floor((value - origin) / size))))

    lon0 = _index(min_lon - lon_pad, -180.0, _GEOHASH_L2_LON_DEG)
    lon1 = _index(max_lon + lon_pad, -180.0, _GEOHASH_L2_LON_DEG)
    lat0 = _index(min_lat - lat_pad, -90.0, _GEOHASH_L2_LAT_DEG)
    lat1 = _index(max_lat + lat_pad, -90.0, _GEOHASH_L2_LAT_DEG)
    return sorted(
        _geohash_l2(x, y)
        for x in range(lon0, lon1 + 1)
        for y in range(lat0, lat1 + 1)
    )


def periods_in_range(
    start: Optional[str], end: Optional[str]
) -> List[Tuple[int, int]]:
    """The available ``(year, month)`` partitions overlapping ``[start, end]``.

    ``start`` / ``end`` are ISO date strings (``"YYYY-MM-DD"`` or ``"YYYY-MM"``);
    either may be ``None`` (open-ended). Returns the subset of
    :data:`AVAILABLE_PERIODS` that falls in the range - the dataset only
    publishes June 2024 and June 2025, so a request outside those yields an
    empty list (and a lookup then returns no records rather than scanning).
    """

    def _key(value: Optional[str], default: Tuple[int, int]) -> Tuple[int, int]:
        if not value:
            return default
        parts = str(value).split("-")
        try:
            year = int(parts[0])
            month = int(parts[1]) if len(parts) > 1 else default[1]
        except (ValueError, IndexError):
            raise ValidationError(
                "invalid date %r; expected 'YYYY-MM-DD' or 'YYYY-MM'" % value,
                source=_SOURCE,
                detail={"parameter": "datetime", "value": value},
            )
        return (year, month)

    lo = _key(start, (0, 0))
    hi = _key(end, (9999, 12))
    if lo > hi:
        raise ValidationError(
            "start %r is after end %r" % (start, end),
            source=_SOURCE,
            detail={"parameter": "datetime", "start": start, "end": end},
        )
    return [p for p in AVAILABLE_PERIODS if lo <= p <= hi]


#: Mean Earth radius (km) for the spherical bbox-area estimate.
_EARTH_RADIUS_KM = 6371.0088


def _validate_lookup_bbox(
    bbox: Sequence[float], max_area_km2: float
) -> Tuple[float, float, float, float]:
    """Validate and area-gate a lookup bbox (self-contained, no cross-deps).

    Accepts ``(min_lon, min_lat, max_lon, max_lat)`` with finite, in-range,
    correctly-ordered ordinates, and rejects a bbox whose approximate area
    exceeds ``max_area_km2`` - mirroring ``geo-vector``'s area gate so a lookup
    never scans an unbounded region.
    """
    import math

    try:
        ordinates = [float(v) for v in bbox]
    except (TypeError, ValueError):
        raise ValidationError(
            "bbox must be four numbers (min_lon, min_lat, max_lon, max_lat)",
            source=_SOURCE,
            detail={"parameter": "bbox", "value": _safe(bbox)},
        )
    if len(ordinates) != 4 or any(math.isnan(v) or math.isinf(v) for v in ordinates):
        raise ValidationError(
            "bbox must be four finite numbers (min_lon, min_lat, max_lon, max_lat)",
            source=_SOURCE,
            detail={"parameter": "bbox", "value": _safe(bbox)},
        )
    min_lon, min_lat, max_lon, max_lat = ordinates
    if not (-180.0 <= min_lon <= 180.0 and -180.0 <= max_lon <= 180.0):
        raise ValidationError(
            "bbox longitudes must be within [-180, 180]",
            source=_SOURCE,
            detail={"parameter": "bbox", "min_lon": min_lon, "max_lon": max_lon},
        )
    if not (-90.0 <= min_lat <= 90.0 and -90.0 <= max_lat <= 90.0):
        raise ValidationError(
            "bbox latitudes must be within [-90, 90]",
            source=_SOURCE,
            detail={"parameter": "bbox", "min_lat": min_lat, "max_lat": max_lat},
        )
    if min_lon >= max_lon or min_lat >= max_lat:
        raise ValidationError(
            "bbox must have min_lon < max_lon and min_lat < max_lat",
            source=_SOURCE,
            detail={"parameter": "bbox", "value": ordinates},
        )

    lon_span = math.radians(max_lon - min_lon)
    area = (
        _EARTH_RADIUS_KM
        * _EARTH_RADIUS_KM
        * lon_span
        * abs(math.sin(math.radians(max_lat)) - math.sin(math.radians(min_lat)))
    )
    if area > max_area_km2:
        raise ValidationError(
            "bbox area %.3f km² exceeds the configured maximum of %.3f km²"
            % (area, max_area_km2),
            source=_SOURCE,
            detail={
                "parameter": "bbox",
                "area_km2": area,
                "max_area_km2": max_area_km2,
            },
        )
    return (min_lon, min_lat, max_lon, max_lat)


def _safe(value: Any) -> Any:
    """A representation of ``value`` that is always JSON-serializable."""
    try:
        import json

        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return repr(value)


def _row_to_record(row: EmbeddingRow) -> EmbeddingRecord:
    """Turn a raw dataset row into an :class:`EmbeddingRecord`."""
    vector = [float(v) for v in row.get("embedding", [])]
    bbox = row.get("bbox") or {}
    if isinstance(bbox, dict):
        bb = (
            float(bbox.get("xmin", 0.0)),
            float(bbox.get("ymin", 0.0)),
            float(bbox.get("xmax", 0.0)),
            float(bbox.get("ymax", 0.0)),
        )
    else:  # struct-like / sequence fallback
        bb = tuple(float(v) for v in bbox)  # type: ignore[assignment]
    metadata = EmbeddingMetadata(
        bbox=bb,
        datetime=str(row.get("datetime", "")),
        source_asset=row.get("stac_item_id"),
        extra={
            "cell_id": row.get("cell_id"),
            "collection": row.get("collection"),
        },
    )
    return EmbeddingRecord(
        id=str(row.get("chips_id") or row.get("cell_id") or "clay-embedding"),
        model=CLAY_V15_MODEL_NAME,
        dimension=len(vector) or CLAY_V15_DIMENSION,
        vector=vector,
        metadata=metadata,
    )


def lookup_embeddings(
    *,
    bbox: Sequence[float],
    start: Optional[str] = None,
    end: Optional[str] = None,
    product: str = "aggregated",
    limit: int = DEFAULT_LOOKUP_LIMIT,
    reader: Optional[EmbeddingReader] = None,
    max_area_km2: float = DEFAULT_MAX_LOOKUP_AREA_KM2,
) -> List[EmbeddingRecord]:
    """Retrieve published Clay v1.5 embeddings overlapping ``bbox`` (bounded).

    Validates and area-gates ``bbox``, resolves the dataset partitions to scan
    (MGRS GZDs for the ``scene`` product, passed to ``reader`` as ``gzds``;
    ``geohash_l2`` cells for ``aggregated``, which the default reader derives
    from ``bbox``; both intersected with the available ``(year, month)``
    periods for the ``[start, end]`` range), then asks ``reader`` for up to
    ``limit`` rows and returns them as :class:`EmbeddingRecord`\\ s. ``limit``
    is clamped to a positive value and always enforced, so the response stays
    small.

    ``product`` is ``"aggregated"`` (default; one record per cell per month) or
    ``"scene"`` (per Sentinel-2 scene). ``reader`` defaults to
    :class:`S3ParquetEmbeddingReader`, which reads the open dataset over
    anonymous S3; inject a reader in tests to avoid network I/O.
    """
    if product not in ("aggregated", "scene"):
        raise ValidationError(
            "unknown product %r; expected 'aggregated' or 'scene'" % product,
            source=_SOURCE,
            detail={"parameter": "product", "value": product},
        )
    if limit <= 0:
        raise ValidationError(
            "limit must be positive (got %r)" % limit,
            source=_SOURCE,
            detail={"parameter": "limit", "value": limit},
        )

    validated = _validate_lookup_bbox(bbox, max_area_km2)
    periods = periods_in_range(start, end)
    if not periods:
        # No published data in the requested range: an empty result, no scan.
        return []
    gzds = gzd_partitions(validated) if product == "scene" else []

    active_reader = reader if reader is not None else S3ParquetEmbeddingReader()
    rows = active_reader(
        product=product,
        bbox=validated,
        periods=periods,
        gzds=gzds,
        limit=limit,
    )

    records: List[EmbeddingRecord] = []
    for row in rows:
        records.append(_row_to_record(row))
        if len(records) >= limit:
            break
    return records


class S3ParquetEmbeddingReader:
    """Default reader: streams matching rows from the open dataset over S3.

    Reads only the pruned partition paths (``gzd=`` partitions for ``scene``,
    ``geohash_l2=`` partitions for ``aggregated``, so the global dataset is
    never scanned), filters rows whose ``bbox`` struct overlaps the query bbox,
    and stops after ``limit`` rows. ``pyarrow`` is a dependency of this package
    but is imported lazily, so importing this module - and the rest of
    ``geo-foundation-models`` - stays cheap and needs no network access.

    A partition prefix that does not exist is skipped (open ocean, or an
    adjacent band with no data). Any other listing or read failure raises
    :class:`~geo_common.errors.UpstreamError`. When *every* candidate partition
    is missing, the product root is listed once: if it has no partitions of the
    expected kind (``geohash_l2=`` / ``gzd=``), the dataset layout has changed
    and an :class:`~geo_common.errors.UpstreamError` names the expected and
    found layout instead of returning an empty result. ``filesystem`` defaults
    to an anonymous ``pyarrow.fs.S3FileSystem``; inject another
    ``pyarrow.fs.FileSystem`` (e.g. ``LocalFileSystem`` with ``bucket`` set to a
    local directory) to read a local mirror.
    """

    def __init__(
        self,
        *,
        bucket: str = CLAY_DATASET_BUCKET,
        prefix: str = CLAY_DATASET_PREFIX,
        region: str = CLAY_DATASET_REGION,
        filesystem: Any = None,
    ) -> None:
        self.bucket = bucket
        self.prefix = prefix
        self.region = region
        self.filesystem = filesystem

    def _partition_paths(
        self,
        product: str,
        periods: Sequence[Tuple[int, int]],
        gzds: Sequence[str],
        geohashes: Sequence[str] = (),
    ) -> List[str]:
        paths: List[str] = []
        for year, month in periods:
            if product == "scene":
                for gzd in gzds:
                    paths.append(
                        "%s/%s/scene/gzd=%s/year=%d/month=%02d/"
                        % (self.bucket, self.prefix, gzd, year, month)
                    )
            else:
                for geohash in geohashes:
                    paths.append(
                        "%s/%s/aggregated/geohash_l2=%s/year=%d/month=%02d/"
                        % (self.bucket, self.prefix, geohash, year, month)
                    )
        return paths

    def __call__(
        self,
        *,
        product: str,
        bbox: Tuple[float, float, float, float],
        periods: Sequence[Tuple[int, int]],
        gzds: Sequence[str],
        limit: int,
    ) -> Iterable[EmbeddingRow]:
        try:
            import numpy as np  # noqa: PLC0415
            import pyarrow.fs as pafs  # noqa: PLC0415
            import pyarrow.parquet as pq  # noqa: PLC0415
        except ImportError as exc:  # pragma: no cover - exercised only without pyarrow
            raise RuntimeError(
                "lookup_embeddings could not import pyarrow, which "
                "geo-foundation-models depends on; the install is incomplete. "
                "Reinstall from the repository root with: uvx --from "
                "./packages/geo-foundation-models geo-foundation-models (or "
                "inject a custom reader)."
            ) from exc

        min_lon, min_lat, max_lon, max_lat = bbox
        fs = (
            self.filesystem
            if self.filesystem is not None
            else pafs.S3FileSystem(anonymous=True, region=self.region)
        )
        wanted = [
            "chips_id",
            "cell_id",
            "stac_item_id",
            "collection",
            "datetime",
            "embedding",
            "bbox",
        ]
        geohashes = geohash_l2_partitions(bbox) if product == "aggregated" else []
        candidates = self._partition_paths(product, periods, gzds, geohashes)

        emitted = 0
        existing = 0
        for path in candidates:
            files = self._list_partition(fs, path)
            if files is None:
                continue
            existing += 1
            for file_path in files:
                try:
                    pf = pq.ParquetFile(fs.open_input_file(file_path))
                    # Cheap first pass: read only the small ``bbox`` struct
                    # column to find rows that overlap the query bbox, so a
                    # file with no overlap is skipped without ever decoding the
                    # large embedding column.
                    bbox_tbl = pf.read(columns=["bbox"])
                    if bbox_tbl.num_rows == 0:
                        continue
                    col = bbox_tbl.column("bbox").combine_chunks()
                    xmin = np.asarray(col.field("xmin"))
                    ymin = np.asarray(col.field("ymin"))
                    xmax = np.asarray(col.field("xmax"))
                    ymax = np.asarray(col.field("ymax"))
                    mask = (
                        (xmin <= max_lon)
                        & (xmax >= min_lon)
                        & (ymin <= max_lat)
                        & (ymax >= min_lat)
                    )
                    match_idx = np.nonzero(mask)[0]
                    if match_idx.size == 0:
                        continue
                    # Only now (a file with matches) decode the full set of
                    # columns, take the bounded set of matching rows, and yield
                    # them.
                    take_idx = match_idx[: max(0, limit - emitted)]
                    rows_tbl = pf.read(columns=wanted).take(take_idx.tolist())
                except OSError as exc:
                    raise UpstreamError(
                        "could not read %s: %s" % (file_path, exc),
                        source=_SOURCE,
                        detail={"path": file_path},
                        original=str(exc) or type(exc).__name__,
                    ) from exc
                for row in rows_tbl.to_pylist():
                    yield row
                    emitted += 1
                    if emitted >= limit:
                        return

        if candidates and existing == 0:
            self._check_layout(fs, product)

    def _check_layout(self, fs, product: str) -> None:
        """Raise if the product root has no partitions of the expected kind.

        Called only when every candidate partition prefix is missing. A root
        that does use the expected partition key means the dataset simply has
        no data for the bbox/period (a legitimate empty result); a root that
        does not means the dataset layout changed and the reader needs an
        update, which must not look like "no embeddings here".
        """
        import pyarrow.fs as pafs  # noqa: PLC0415

        root = "%s/%s/%s" % (self.bucket, self.prefix, product)
        expected = "geohash_l2=" if product == "aggregated" else "gzd="
        try:
            info = fs.get_file_info(root)
            if info.type == pafs.FileType.NotFound:
                names: List[str] = []
            else:
                names = sorted(
                    entry.base_name
                    for entry in fs.get_file_info(
                        pafs.FileSelector(root, recursive=False)
                    )
                )
        except OSError as exc:
            raise UpstreamError(
                "could not list %s: %s" % (root, exc),
                source=_SOURCE,
                detail={"path": root},
                original=str(exc) or type(exc).__name__,
            ) from exc
        if any(name.startswith(expected) for name in names):
            return
        found = ", ".join(names[:5]) if names else "nothing; the path does not exist"
        if len(names) > 5:
            found += ", ..."
        raise UpstreamError(
            "Clay dataset layout differs from what the reader expects: no "
            "'%s...' partitions under %s (found: %s); lookup_embeddings needs "
            "an update" % (expected, root, found),
            source=_SOURCE,
            detail={"root": root, "expected": expected, "found": names[:5]},
        )

    @staticmethod
    def _list_partition(fs, path: str) -> Optional[List[str]]:
        """List ``*.parquet`` files directly under ``path``.

        Returns ``None`` when the partition prefix does not exist, so the
        caller can skip it. Any other listing failure (access denied, network,
        a throttled request) raises :class:`UpstreamError` rather than being
        mistaken for an empty partition.
        """
        import pyarrow.fs as pafs  # noqa: PLC0415

        try:
            info = fs.get_file_info(path.rstrip("/"))
            if info.type == pafs.FileType.NotFound:
                return None
            infos = fs.get_file_info(pafs.FileSelector(path, recursive=False))
        except OSError as exc:
            raise UpstreamError(
                "could not list %s: %s" % (path, exc),
                source=_SOURCE,
                detail={"path": path},
                original=str(exc) or type(exc).__name__,
            ) from exc
        return sorted(
            entry.path
            for entry in infos
            if entry.type == pafs.FileType.File and entry.path.endswith(".parquet")
        )
