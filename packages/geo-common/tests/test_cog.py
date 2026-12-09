"""Tests for the shared byte-range COG reader now living in geo-common.

These give the moved reader its own coverage (it is also exercised via
``geo-raster``'s re-export). They build deterministic in-memory COGs with
``geo_common.testing`` and read windows through :class:`geo_common.cog.CogReader`,
including a floating-point predictor (3) asset.
"""

from __future__ import annotations

import struct
import zlib

import pytest

from geo_common.cog import MAX_TILE_SAMPLES, CogReader, HttpRangeReader, _lzw_decode
from geo_common.errors import UpstreamError
from geo_common.testing import RecordingByteRangeReader, build_cog

_GT = (0.0, 1.0, 0.0, 4.0, 0.0, -1.0)


async def test_reads_uint16_cog_window_across_tiles() -> None:
    values = [i for i in range(16)]
    cog = build_cog(
        width=4, height=4, tile_width=2, tile_height=2,
        bands=[values], dtype="uint16", geotransform=_GT,
    )
    reader = CogReader(RecordingByteRangeReader(cog), source_id="mem")
    meta = await reader.open()
    assert (meta.width, meta.height) == (4, 4)
    band = await reader.read_window_pixels(col_off=0, row_off=0, width=4, height=4, bands=[1])
    assert band[0] == pytest.approx(values)


async def test_reads_float32_predictor3_cog() -> None:
    values = [float(i) * 0.5 - 3.0 for i in range(16)]
    cog = build_cog(
        width=4, height=4, tile_width=4, tile_height=4,
        bands=[values], dtype="float32", geotransform=_GT,
        compression="deflate", predictor=3,
    )
    reader = CogReader(RecordingByteRangeReader(cog), source_id="mem")
    await reader.open()
    band = await reader.read_window_pixels(col_off=0, row_off=0, width=4, height=4, bands=[1])
    assert band[0] == pytest.approx(values, rel=1e-3, abs=1e-3)


def test_http_range_reader_resolves_s3_to_https() -> None:
    """The shared HttpRangeReader resolves s3:// to a virtual-hosted HTTPS host."""
    r = HttpRangeReader("s3://amzn-s3-demo-bucket/path/to/asset.tif", http=None, region="us-west-2")
    assert r._url == "https://amzn-s3-demo-bucket.s3.us-west-2.amazonaws.com/path/to/asset.tif"


async def _open_meta(**kwargs):
    cog = build_cog(
        width=4, height=4, tile_width=4, tile_height=4,
        bands=[[0] * 16], dtype="uint16", geotransform=_GT, **kwargs,
    )
    return await CogReader(RecordingByteRangeReader(cog), source_id="mem").open()


async def test_geokeys_projected_epsg() -> None:
    """GeoKeyDirectory parsing: a projected model yields ProjectedCSType's code."""
    meta = await _open_meta(epsg=32613)
    assert meta.model_type == 1
    assert meta.epsg == 32613
    assert meta.crs == "EPSG:32613"


async def test_geokeys_geographic_epsg() -> None:
    """A geographic model yields GeographicType's code."""
    meta = await _open_meta(epsg=4326)
    assert meta.model_type == 2
    assert meta.epsg == 4326
    assert meta.crs == "EPSG:4326"


async def test_geokeys_absent_is_none() -> None:
    """A file without a GeoKeyDirectory declares no CRS."""
    meta = await _open_meta()
    assert meta.model_type is None
    assert meta.epsg is None
    assert meta.crs is None


async def test_geokeys_user_defined_is_none() -> None:
    """A user-defined (32767) CRS has no EPSG code; the model type is kept."""
    meta = await _open_meta(epsg=32767)
    assert meta.model_type == 1
    assert meta.epsg is None
    assert meta.crs is None


@pytest.mark.parametrize(
    "raw",
    [
        None,
        [],
        [1, 1, 0],                      # header too short
        [1, 1, 0, 3, 1024, 0, 1, 1],    # declares 3 keys, carries 1
        [1, 1, 0, -1],                  # negative key count
        ["x", 1, 0, 0],                 # not integers
        [1.0, 1.0, 0.0, 1.0, 1024.0, 0.0, 1.0, float("inf")],  # DOUBLE-typed, inf value
        [1, 1, 0, float("inf")],        # inf key count
    ],
)
def test_geokeys_malformed_directory_is_none(raw) -> None:
    """A malformed GeoKeyDirectory never raises; it declares no CRS."""
    assert CogReader._parse_geokeys(raw) == (None, None)


async def test_header_only_cog_opens_with_large_extent() -> None:
    """``header_only`` builds a valid header and tile index without pixel data."""
    cog = build_cog(
        width=2048, height=2048, tile_width=1024, tile_height=1024,
        bands=[[]], dtype="uint16", geotransform=_GT, header_only=True,
    )
    assert len(cog) < 4096
    meta = await CogReader(RecordingByteRangeReader(cog), source_id="mem").open()
    assert (meta.width, meta.height, meta.samples_per_pixel) == (2048, 2048, 1)
    assert len(meta.tile_offsets) == 4


# ---------------------------------------------------------------------------
# Bounded tile decode (18-P1)
# ---------------------------------------------------------------------------


def _single_tile_header(tile: int, *, bands: int = 1, planar_config: int = 1) -> bytes:
    """A header-only COG made of one ``tile`` x ``tile`` tile (per plane)."""
    return build_cog(
        width=tile, height=tile, tile_width=tile, tile_height=tile,
        bands=[[]] * bands, dtype="uint8", geotransform=_GT,
        planar_config=planar_config, header_only=True,
    )


async def test_oversized_tile_refused_at_open_without_tile_read() -> None:
    cog = _single_tile_header(4096)
    reader = RecordingByteRangeReader(cog)
    with pytest.raises(UpstreamError) as exc:
        await CogReader(reader, source_id="mem").open()
    message = str(exc.value)
    assert "4096 x 4096 pixels x 1 sample(s) = 16,777,216 values per tile" in message
    assert f"{MAX_TILE_SAMPLES:,}" in message
    tile_offset = len(cog) - 1  # the one 1-byte placeholder tile ends the file
    assert tile_offset not in reader.fetched_offsets()


@pytest.mark.parametrize(
    ("tile", "bands", "planar_config", "opens"),
    [
        (2048, 1, 1, True),    # exactly MAX_TILE_SAMPLES
        (1024, 4, 1, True),    # 1024 x 1024 x 4 interleaved
        (1024, 5, 1, False),   # one sample per pixel too many
        (2048, 3, 2, True),    # separate planes: one band per tile read
    ],
)
async def test_tile_sample_limit(tile: int, bands: int, planar_config: int, opens: bool) -> None:
    cog = _single_tile_header(tile, bands=bands, planar_config=planar_config)
    reader = CogReader(RecordingByteRangeReader(cog), source_id="mem")
    if opens:
        meta = await reader.open()
        assert meta.tile_width == tile
    else:
        with pytest.raises(UpstreamError):
            await reader.open()


async def test_tile_byte_count_over_bound_refused_before_read() -> None:
    values = list(range(16))
    cog = build_cog(
        width=4, height=4, tile_width=4, tile_height=4,
        bands=[values], dtype="uint16", geotransform=_GT,
    )
    source = RecordingByteRangeReader(cog)
    reader = CogReader(source, source_id="mem")
    meta = await reader.open()
    tile_offset = meta.tile_offsets[0]
    expected = 16 * 2
    meta.tile_byte_counts[0] = 2 * expected + 1024  # the bound itself is allowed
    assert (await reader.read_window_pixels(col_off=0, row_off=0, width=4, height=4, bands=[1]))[0] == values
    source.reads.clear()
    meta.tile_byte_counts[0] = 2 * expected + 1025
    with pytest.raises(UpstreamError) as exc:
        await reader.read_window_pixels(col_off=0, row_off=0, width=1, height=1, bands=[1])
    assert "1,089 bytes" in str(exc.value)
    assert tile_offset not in source.fetched_offsets()


async def test_deflate_tile_inflating_past_its_size_reads_correct_window() -> None:
    values = [i * 3 for i in range(16)]
    cog = build_cog(
        width=4, height=4, tile_width=4, tile_height=4,
        bands=[values], dtype="uint16", geotransform=_GT, compression="deflate",
    )
    tile = struct.pack("<16H", *values)
    payload = zlib.compress(tile + b"\xff" * (9 * len(tile)))  # inflates to 10x
    reader = CogReader(RecordingByteRangeReader(cog + payload), source_id="mem")
    meta = await reader.open()
    meta.tile_offsets[0] = len(cog)
    meta.tile_byte_counts[0] = len(payload)
    band = await reader.read_window_pixels(col_off=1, row_off=1, width=2, height=2, bands=[1])
    assert band[0] == [values[5], values[6], values[9], values[10]]


def _lzw_zero_run_stream() -> bytes:
    """Hand-packed 9-bit TIFF LZW: Clear, 0, then 258..509 (growing zero runs)."""
    codes = [256, 0] + list(range(258, 510)) + [257]
    bits = 0
    nbits = 0
    out = bytearray()
    for code in codes:
        bits = (bits << 9) | code
        nbits += 9
        while nbits >= 8:
            nbits -= 8
            out.append((bits >> nbits) & 0xFF)
    if nbits:
        out.append((bits << (8 - nbits)) & 0xFF)
    return bytes(out)


def test_lzw_decode_stops_at_max_out() -> None:
    stream = _lzw_zero_run_stream()
    full = _lzw_decode(stream)
    assert len(full) == 32_131 and set(full) == {0}
    capped = _lzw_decode(stream, max_out=10)
    assert capped == b"\x00" * 10
    assert _lzw_decode(stream, max_out=40_000) == full
