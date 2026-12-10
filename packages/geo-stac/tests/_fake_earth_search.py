"""A fake Earth Search ``/search`` endpoint for the geo-stac paging tests.

:class:`FakeEarthSearch` is an ``httpx.MockTransport`` handler that answers a
STAC item-search POST the way Earth Search v1 does (checked live on
2026-12-09):

* the page is ``features[next:next+limit]`` of the matching items, with
  ``numberMatched``, ``numberReturned`` and ``context.matched``;
* a ``rel="next"`` link with ``method: POST, merge: false`` and a body that
  repeats the request plus ``next`` is returned whenever the page has at least
  one feature, **including the last page**;
* a page ``limit`` above ``max_page`` (267 live) answers HTTP 502
  ``{"message": "Internal server error"}``;
* the Query extension (``eo:cloud_cover`` with ``lt``/``lte``/``gt``/``gte``)
  and ``sortby`` are applied; an unprefixed sort field other than ``id`` or
  ``collection`` answers HTTP 400 ``No mapping found for [<field>]``.

Features look like Earth Search Sentinel-2 L2A items: real id, datetime and
bbox formats, ``grid:code``, ``earthsearch:boa_offset_applied``, and the 35
asset keys with hrefs of the live length. Every request body is recorded in
``requests``.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional

import httpx

SEARCH_URL = "https://earth-search.aws.element84.com/v1/search"

#: Earth Search v1 ``sentinel-2-l2a`` COG asset key -> file name.
_COG_ASSETS = {
    "aot": "AOT.tif",
    "blue": "B02.tif",
    "coastal": "B01.tif",
    "green": "B03.tif",
    "nir": "B08.tif",
    "nir08": "B8A.tif",
    "nir09": "B09.tif",
    "red": "B04.tif",
    "rededge1": "B05.tif",
    "rededge2": "B06.tif",
    "rededge3": "B07.tif",
    "scl": "SCL.tif",
    "swir16": "B11.tif",
    "swir22": "B12.tif",
    "visual": "TCI.tif",
    "wvp": "WVP.tif",
}

#: The non-band assets of a live item.
_OTHER_ASSETS = {
    "granule_metadata": "granule_metadata.xml",
    "thumbnail": "thumbnail.jpg",
    "tileinfo_metadata": "tileinfo_metadata.json",
}

#: MGRS tiles over Denver, cycled so ids stay unique.
_TILES = ("13SDD", "13SED", "13TDE", "13TEE")


def make_feature(index: int, *, cloud: Optional[float]) -> Dict[str, Any]:
    """A Sentinel-2 L2A feature shaped like Earth Search's (35 assets)."""
    tile = _TILES[index % len(_TILES)]
    day = datetime(2024, 4, 1, 17, 58, 49, 24000, tzinfo=timezone.utc) + timedelta(
        days=index // len(_TILES)
    )
    sat = "S2A" if index % 2 == 0 else "S2B"
    item_id = "%s_%s_%s_0_L2A" % (sat, tile, day.strftime("%Y%m%d"))
    prefix = "https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/%s/%s/%s/%d/%d/%s" % (
        tile[:2],
        tile[2],
        tile[3:],
        day.year,
        day.month,
        item_id,
    )
    jp2_prefix = "s3://sentinel-s2-l2a/tiles/%s/%s/%s/%d/%d/%d/0" % (
        tile[:2],
        tile[2],
        tile[3:],
        day.year,
        day.month,
        day.day,
    )
    assets: Dict[str, Dict[str, Any]] = {}
    for key, name in _COG_ASSETS.items():
        assets[key] = {
            "href": "%s/%s" % (prefix, name),
            "type": "image/tiff; application=geotiff; profile=cloud-optimized",
            "roles": ["data"],
        }
    for key, name in _OTHER_ASSETS.items():
        assets[key] = {"href": "%s/%s" % (prefix, name), "roles": ["metadata"]}
    for key, name in _COG_ASSETS.items():
        assets["%s-jp2" % key] = {
            "href": "%s/%s" % (jp2_prefix, name.replace(".tif", ".jp2")),
            "type": "image/jp2",
            "roles": ["data"],
        }
    properties: Dict[str, Any] = {
        "datetime": day.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        "grid:code": "MGRS-%s" % tile,
        "earthsearch:boa_offset_applied": True,
        "mgrs:utm_zone": int(tile[:2]),
        "mgrs:latitude_band": tile[2],
        "mgrs:grid_square": tile[3:],
        "platform": "sentinel-2a" if sat == "S2A" else "sentinel-2b",
    }
    if cloud is not None:
        properties["eo:cloud_cover"] = cloud
    return {
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": item_id,
        "collection": "sentinel-2-l2a",
        "bbox": [
            -106.16761290616306 + 0.001 * index,
            38.755202928221415,
            -104.88608605736991 + 0.001 * index,
            39.7502030226425,
        ],
        "geometry": {"type": "Point", "coordinates": [-105.5, 39.2]},
        "properties": properties,
        "assets": assets,
        "links": [],
    }


def _default_cloud(index: int) -> float:
    return round((index * 37.123457) % 100, 6)


class FakeEarthSearch:
    """An ``httpx.MockTransport`` handler mimicking Earth Search ``/search``."""

    def __init__(
        self,
        n_items: int,
        *,
        cloud: Callable[[int], Optional[float]] = _default_cloud,
        max_page: int = 267,
    ) -> None:
        self.features = [make_feature(i, cloud=cloud(i)) for i in range(n_items)]
        self.max_page = max_page
        self.requests: List[Dict[str, Any]] = []

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else {}
        self.requests.append(body)
        limit = int(body.get("limit", 10))
        if limit > self.max_page:
            return httpx.Response(502, json={"message": "Internal server error"})

        matching = list(self.features)
        cloud_query = (body.get("query") or {}).get("eo:cloud_cover") or {}
        for op, bound in cloud_query.items():
            matching = [f for f in matching if _compare(f, op, bound)]

        for spec in reversed(body.get("sortby") or []):
            field = spec["field"]
            if field in ("id", "collection"):
                getter = lambda f, k=field: f[k]  # noqa: E731
            elif field.startswith("properties."):
                name = field[len("properties."):]
                getter = lambda f, k=name: f["properties"].get(k, 0)  # noqa: E731
            else:
                return httpx.Response(
                    400,
                    json={
                        "code": "BadRequest",
                        "description": "No mapping found for [%s] in order to sort on"
                        % field,
                    },
                )
            matching.sort(key=getter, reverse=spec.get("direction") == "desc")

        offset = int(body.get("next", 0))
        page = matching[offset : offset + limit]
        links: List[Dict[str, Any]] = [
            {"rel": "root", "href": "https://earth-search.aws.element84.com/v1/"}
        ]
        if page:
            next_body = {k: v for k, v in body.items() if k != "next"}
            next_body["next"] = str(offset + limit)
            links.insert(
                0,
                {
                    "rel": "next",
                    "title": "Next page of Items",
                    "method": "POST",
                    "href": SEARCH_URL,
                    "merge": False,
                    "body": next_body,
                },
            )
        return httpx.Response(
            200,
            json={
                "type": "FeatureCollection",
                "stac_version": "1.0.0",
                "context": {
                    "limit": limit,
                    "matched": len(matching),
                    "returned": len(page),
                },
                "numberMatched": len(matching),
                "numberReturned": len(page),
                "features": page,
                "links": links,
            },
        )


def _compare(feature: Dict[str, Any], op: str, bound: float) -> bool:
    value = feature["properties"].get("eo:cloud_cover")
    if value is None:
        return False
    return {
        "lt": value < bound,
        "lte": value <= bound,
        "gt": value > bound,
        "gte": value >= bound,
        "eq": value == bound,
    }[op]
