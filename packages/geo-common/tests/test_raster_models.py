"""Tests for the shared raster/zone result models (``geo_common.raster_models``).

``ZoneStat.hint`` is new and optional: a result without a hint must serialize
exactly as before (no ``hint`` key), so every existing ``zonal_statistics`` and
``zonal_band_math`` JSON output stays byte-identical.
"""

from __future__ import annotations

from geo_common.raster_models import ZoneStat
from geo_common.runtime import tool_result_to_text


def test_zone_stat_omits_hint_when_none() -> None:
    text = tool_result_to_text([ZoneStat(zone_id="a", statistics={"mean": 1.0})])
    assert text == '[{"zone_id": "a", "statistics": {"mean": 1.0}, "no_data": false}]'


def test_zone_stat_includes_hint_when_set() -> None:
    stat = ZoneStat(
        zone_id="a", statistics={"mean": None}, no_data=True, hint="zones look like lon/lat"
    )
    assert stat.model_dump()["hint"] == "zones look like lon/lat"
    assert tool_result_to_text([stat]) == (
        '[{"zone_id": "a", "statistics": {"mean": null}, "no_data": true, '
        '"hint": "zones look like lon/lat"}]'
    )
