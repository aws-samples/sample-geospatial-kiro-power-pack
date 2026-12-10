"""STAC catalog search for ``geo-stac`` (Requirements 7.1, 7.12).

This module implements the MVP Pillar A discovery capability: a STAC catalog
search that wraps an external STAC API (Earth Search / Element 84 by default,
or any STAC-API-compliant endpoint such as Microsoft Planetary Computer) and
adapts it to the Power Pack conventions.

Behavior contract (design.md "Pillar A — Data Connectors"):

* :func:`stac_search_result` (the ``stac_search`` MCP tool) returns a
  :class:`StacItemSearchResult`: the catalog's match count
  (``number_matched``, ``None`` when the catalog does not report one), how
  many items were returned, whether ``limit`` cut the result short
  (``truncated``), and the items, **each** carrying its asset references
  and its spatial + temporal metadata (Requirement 7.1), or, with
  ``summary=True``, a compact :class:`StacItemSummary` per item.
  :func:`stac_search` returns only the item list, for library callers.
* It returns **at most** the configured maximum of :data:`MAX_ITEMS` (1,000)
  items per call, clamping a larger requested ``limit`` down to the cap
  (Requirement 7.1). The default ``limit`` is :data:`DEFAULT_LIMIT` (100).
* It pages: each request asks for at most :data:`PAGE_SIZE_MAX` (100) items
  and the search follows the catalog's ``rel="next"`` link (honoring its
  ``method``, ``href``, ``body`` and ``merge``) until ``limit`` items are
  collected, a page returns fewer items than requested, ``numberMatched`` is
  reached, or there is no next link. Earth Search returns a next link even on
  its last page, so the short-page rule is what stops a one-page search after
  one request. One large page fails on Earth Search (HTTP 502 above about 267
  Sentinel-2 items), which is why the page size is bounded. Paging also stops
  on a page that adds no items or on a next request already sent; a next link
  to another scheme, host or port, or more than ``ceil(limit / page) + 2``
  pages, raises :class:`~geo_common.errors.UpstreamError` instead of returning
  a partial list.
* It validates every user-supplied parameter *before* any network call and
  raises a :class:`~geo_common.errors.ValidationError` (taxonomy
  ``validation``) naming the invalid parameter for a malformed bounding box, an
  out-of-range coordinate, a non-positive limit, an unparseable datetime, a
  time range whose start is later than its end (Requirement 7.12), an
  out-of-range ``max_cloud_coverage``, or a malformed ``sortby``.
* A catalog that rejects a request with HTTP 4xx raises an error instead of
  yielding an empty result: 400/422 -> ``validation``, 404 -> ``not-found``,
  any other 4xx -> ``upstream``. The shared client already raises for 401,
  403, 429 and 5xx.

The single async :class:`~geo_common.http.HttpClient` from ``geo-common`` is
used for the outbound requests to the STAC ``/search`` endpoint, so
retry/backoff, rate-limit handling, and the 30-second per-request timeout
(Requirement 7.1's "within 30 seconds") are all inherited from the shared
client.

Python 3.10+ : uses ``from __future__ import annotations`` and ``X | None``
union syntax is therefore evaluated lazily where written in annotations.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import httpx
from pydantic import BaseModel, Field

from geo_common.errors import (
    GeoError,
    NotFoundError,
    UpstreamError,
    ValidationError,
)
from geo_common.http import HttpClient

__all__ = [
    "StacItem",
    "StacItemSummary",
    "StacItemSearchResult",
    "stac_search",
    "stac_search_result",
    "stac_search_multi",
    "StacSourceStatus",
    "StacSearchResult",
    "CollectionInfo",
    "CollectionList",
    "list_collections",
    "KNOWN_STAC_ENDPOINTS",
    "DEFAULT_STAC_API_URL",
    "MAX_ITEMS",
    "MAX_COLLECTIONS",
    "MAX_COLLECTION_PAGES",
    "DEFAULT_LIMIT",
    "PAGE_SIZE_MAX",
]

#: The configured maximum number of items returned per call (Requirement
#: 7.1). A requested ``limit`` larger than this is clamped down to it.
MAX_ITEMS: int = 1000

#: Default ``limit`` for :func:`stac_search` and :func:`stac_search_multi`.
#: 100 full Earth Search Sentinel-2 items are about 2 MB; the old default of
#: 1,000 would page to about 21 MB.
DEFAULT_LIMIT: int = 100

#: Largest page :func:`stac_search` requests from a catalog. Earth Search
#: answers HTTP 502 for a single Sentinel-2 page above about 267 items.
PAGE_SIZE_MAX: int = 100

#: Cap on collections returned by :func:`list_collections`, and on how many a
#: single call will page through, so a large catalog (e.g. Planetary Computer's
#: ~135) can be listed without an unbounded/flooding response.
MAX_COLLECTIONS: int = 500

#: Default STAC API root used when no explicit ``api_url`` is supplied. Earth
#: Search (Element 84) is an open, no-credential STAC API.
DEFAULT_STAC_API_URL: str = "https://earth-search.aws.element84.com/v1"

#: The open STAC API roots the federated :func:`stac_search_multi` queries by
#: default. Each is a STAC-API ``/search``-capable endpoint; per-source failures
#: degrade gracefully (the source is marked failed and the rest still return).
#:
#: Notes on the roster (verified against the live APIs):
#:
#: * ``earth-search`` and ``usgs`` return matches for a bbox/datetime query
#:   **without** a ``collections`` filter.
#: * ``planetary-computer`` and ``cmr-stac`` (LP DAAC) return **nothing** unless
#:   a ``collections`` filter is supplied — always pass ``collections`` for them.
#: * ``cmr-stac`` targets the searchable **LPCLOUD** provider sub-catalog (HLS,
#:   MODIS, …); the CMR-STAC *root* (``/stac``) is a catalog-of-catalogs and is
#:   not itself searchable, so it is not used here.
#: * ``copernicus`` is the Copernicus Data Space STAC API at
#:   ``stac.dataspace.copernicus.eu/v1``. It serves Sentinel missions
#:   (``sentinel-2-l2a``, ``sentinel-1-grd``, …) as well as CLMS land-monitoring
#:   and Contributing Missions products (burned area, FAPAR/LAI, land cover, …);
#:   pass a ``collections`` filter. Its item ids and asset keys differ from
#:   Earth Search's (``S2B_MSIL2A_…``, ``B04_10m``). The older
#:   ``catalogue.dataspace.copernicus.eu/stac`` root lists the same 443
#:   collections but returns next links on ``stac.dataspace.copernicus.eu``,
#:   which the same-origin paging rule refuses, so the API host is used
#:   directly (checked live 2026-12-09).
#:
#: Collection ids differ per catalog, so one ``collections=[...]`` in the
#: federated search only matches the catalogs that use those ids (e.g. Earth
#: Search and Planetary Computer both use ``sentinel-2-l2a``; USGS uses
#: ``landsat-c2l2-sr``).
KNOWN_STAC_ENDPOINTS: Dict[str, str] = {
    "earth-search": "https://earth-search.aws.element84.com/v1",
    "planetary-computer": "https://planetarycomputer.microsoft.com/api/stac/v1",
    "cmr-stac": "https://cmr.earthdata.nasa.gov/stac/LPCLOUD",
    "copernicus": "https://stac.dataspace.copernicus.eu/v1",
    "usgs": "https://landsatlook.usgs.gov/stac-server",
}

#: Hosts of :data:`KNOWN_STAC_ENDPOINTS`. :func:`list_collections` quotes a
#: catalog's 4xx error text only when the page came from one of these hosts.
_KNOWN_CATALOG_HOSTS = frozenset(httpx.URL(u).host for u in KNOWN_STAC_ENDPOINTS.values())

#: Most pages :func:`list_collections` fetches in one call.
MAX_COLLECTION_PAGES: int = 50

#: The secret-free source identifier used on errors raised from this module.
_SOURCE = "geo-stac"


class StacItem(BaseModel):
    """A STAC item returned by :func:`stac_search` (Requirement 7.1).

    Each item carries its asset references (``assets``) and its spatial
    (``bbox``) and temporal (``datetime``) metadata, as required by Requirement
    7.1, plus its STAC ``properties`` for downstream selection.
    """

    id: str
    #: ``(west, south, east, north)`` in EPSG:4326 decimal degrees.
    bbox: Tuple[float, float, float, float]
    #: ISO-8601 timestamp (or interval start) describing the item's time.
    datetime: str
    #: STAC asset references keyed by asset name (Requirement 7.1).
    assets: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    #: STAC item properties.
    properties: Dict[str, Any] = Field(default_factory=dict)


class StacItemSummary(BaseModel):
    """A compact STAC item, returned by :func:`stac_search` with ``summary=True``.

    About 220 characters per item plus about 130 per asset href, against about
    21 KB for a full Earth Search Sentinel-2 :class:`StacItem`. ``hrefs`` holds
    only the asset keys named in ``assets``.
    """

    id: str = Field(description="The STAC item id.")
    datetime: str = Field(
        description="ISO-8601 acquisition time (or interval start)."
    )
    cloud_cover: Optional[float] = Field(
        default=None,
        description="properties['eo:cloud_cover'] in percent, or null.",
    )
    bbox: Tuple[float, float, float, float] = Field(
        description="(west, south, east, north) in EPSG:4326, rounded to 4 decimals."
    )
    mgrs_tile: Optional[str] = Field(
        default=None,
        description="MGRS tile id such as '13SDD' (Sentinel-2), or null.",
    )
    boa_offset_applied: Optional[bool] = Field(
        default=None,
        description=(
            "properties['earthsearch:boa_offset_applied'] (Earth Search "
            "Sentinel-2 L2A), or null."
        ),
    )
    hrefs: Dict[str, str] = Field(
        default_factory=dict,
        description="Asset key -> href for the keys named in 'assets' that the item has.",
    )


class StacItemSearchResult(BaseModel):
    """The result of :func:`stac_search_result` and of the ``stac_search`` MCP tool.

    The counts come before ``items`` so that a preview of a large result still
    shows them.
    """

    number_matched: Optional[int] = Field(
        default=None,
        description=(
            "Total items the catalog says match the search ('numberMatched' or "
            "'context.matched'), or null when the catalog does not report a "
            "count (Planetary Computer and Copernicus do not)."
        ),
    )
    returned: int = Field(description="Number of items in 'items'.")
    truncated: bool = Field(
        description=(
            "True when more items matched than 'limit' allowed, so 'items' is "
            "not the full result. Catalogs return the newest items first, so "
            "the items left out are the oldest. Raise 'limit' (at most 1,000) "
            "or search shorter periods to get them. For a catalog that reports "
            "no count, this is also true when exactly 'limit' items matched "
            "and the catalog still offered another page."
        )
    )
    items: List[Union[StacItem, StacItemSummary]] = Field(
        default_factory=list,
        description="The returned items: full STAC items, or summaries with summary=true.",
    )


async def stac_search(
    *,
    bbox: Tuple[float, float, float, float],
    datetime_range: Tuple[str, str],
    collections: Optional[List[str]] = None,
    limit: int = DEFAULT_LIMIT,
    http: Optional[HttpClient] = None,
    api_url: str = DEFAULT_STAC_API_URL,
    max_cloud_coverage: Optional[float] = None,
    sortby: Optional[str] = None,
    summary: bool = False,
    assets: Optional[List[str]] = None,
    page_size: int = PAGE_SIZE_MAX,
) -> List[Union[StacItem, StacItemSummary]]:
    """Search a STAC catalog and return only the items.

    Same parameters, paging and errors as :func:`stac_search_result`, which
    also reports the catalog's match count and whether ``limit`` cut the
    result short. Use that function (as the ``stac_search`` MCP tool does)
    whenever the caller needs to know whether it has every match.
    """
    result = await stac_search_result(
        bbox=bbox,
        datetime_range=datetime_range,
        collections=collections,
        limit=limit,
        http=http,
        api_url=api_url,
        max_cloud_coverage=max_cloud_coverage,
        sortby=sortby,
        summary=summary,
        assets=assets,
        page_size=page_size,
    )
    return result.items


async def stac_search_result(
    *,
    bbox: Tuple[float, float, float, float],
    datetime_range: Tuple[str, str],
    collections: Optional[List[str]] = None,
    limit: int = DEFAULT_LIMIT,
    http: Optional[HttpClient] = None,
    api_url: str = DEFAULT_STAC_API_URL,
    max_cloud_coverage: Optional[float] = None,
    sortby: Optional[str] = None,
    summary: bool = False,
    assets: Optional[List[str]] = None,
    page_size: int = PAGE_SIZE_MAX,
) -> StacItemSearchResult:
    """Search a STAC catalog by spatial + temporal parameters.

    Returns the items together with the catalog's match count and whether
    ``limit`` cut the result short (see :class:`StacItemSearchResult`).

    Results are paged: each request asks for at most ``page_size`` items and
    the search follows the catalog's ``rel="next"`` link until ``limit`` items
    are collected, a page returns fewer items than it requested,
    ``numberMatched`` (or ``context.matched``) is reached, a page adds no
    items, the next request was already sent, or there is no next link. A POST
    next link is followed with its ``body`` as given (``merge: false``) or
    merged into the current body (``merge: true``); a next link without a
    method is followed with GET. Next links are resolved against the page URL
    and followed only on the catalog's own scheme, host and port.

    Parameters
    ----------
    bbox:
        ``(west, south, east, north)`` in EPSG:4326 decimal degrees. Longitudes
        must lie in ``[-180, 180]`` and latitudes in ``[-90, 90]`` with
        ``west <= east`` and ``south <= north`` (Requirement 7.12).
    datetime_range:
        ``(start, end)`` ISO-8601 timestamps. ``start`` must not be later than
        ``end`` (Requirement 7.12).
    collections:
        Optional list of STAC collection ids to restrict the search to.
    limit:
        Requested maximum number of items, default :data:`DEFAULT_LIMIT`
        (100). Clamped to :data:`MAX_ITEMS` (1,000); must be a positive
        integer (Requirements 7.1, 7.12).
    http:
        Optional shared :class:`~geo_common.http.HttpClient`. A client is
        created (and closed) for the call when omitted; tests inject a client
        wired to an ``httpx.MockTransport``.
    api_url:
        STAC API root. Defaults to Earth Search (Element 84).
    max_cloud_coverage:
        Optional cloud-cover ceiling in percent, ``0``-``100`` inclusive. Sent
        as the STAC Query extension ``{"eo:cloud_cover": {"lte": value}}``;
        the catalog evaluates it, so items without ``eo:cloud_cover`` don't
        match.
    sortby:
        Optional comma-separated sort fields, each with an optional leading
        ``-`` (descending) or ``+`` (ascending, the default), e.g.
        ``"eo:cloud_cover"`` or ``"eo:cloud_cover,-datetime"``. ``id`` and
        ``collection`` are sent as is, ``properties.<name>`` is kept, and any
        other name is sent as ``properties.<name>``.
    summary:
        ``True`` returns a :class:`StacItemSummary` per item instead of the
        full :class:`StacItem`.
    assets:
        Optional asset keys to keep. With ``summary=True`` they select the
        ``hrefs``; otherwise each full item's ``assets`` is trimmed to them.
        Keys an item lacks are skipped.
    page_size:
        Largest page requested, ``1``..:data:`PAGE_SIZE_MAX`. Internal; not
        exposed on the MCP tool.

    Returns
    -------
    StacItemSearchResult
        ``items`` (at most :data:`MAX_ITEMS`), each with asset references and
        spatio-temporal metadata (Requirement 7.1), or their summaries;
        ``returned``; ``number_matched`` (``None`` when the catalog reports no
        count); and ``truncated``, which is ``True`` when the search stopped at
        ``limit`` while more items matched: a page held more items than were
        taken, or the catalog's count exceeds the items seen, or (with no
        count) the catalog still offered a next page.

    Raises
    ------
    ValidationError
        Before any request, for a malformed bounding box, an out-of-range
        coordinate, a non-positive ``limit``, an unparseable datetime, a
        ``start`` later than ``end`` (Requirement 7.12), or a malformed
        ``max_cloud_coverage``, ``sortby``, ``summary``, ``assets`` or
        ``page_size``. Also when the catalog answers HTTP 400 or 422.
    NotFoundError
        When the catalog answers HTTP 404.
    UpstreamError
        When the catalog answers any other HTTP 4xx (401, 403, 429 and 5xx are
        raised by the shared client); when a next link points to another
        scheme, host or port (the message names both origins); or when the
        catalog still returns next links after ``ceil(limit / page_size) + 2``
        pages. No partial list is returned in these cases.
    """
    # --- Validate inputs before any network call (Requirement 7.12) ---------
    validated_bbox = _validate_bbox(bbox)
    start, end = _validate_datetime_range(datetime_range)
    effective_limit = _validate_and_cap_limit(limit)
    cloud_ceiling = _validate_max_cloud_coverage(max_cloud_coverage)
    sort_spec = _parse_sortby(sortby)
    want_summary = _validate_summary(summary)
    asset_keys = _validate_assets(assets)
    page_limit = _validate_page_size(page_size)

    body: Dict[str, Any] = {
        "bbox": list(validated_bbox),
        "datetime": "%s/%s" % (
            _normalize_datetime_bound(start, is_end=False),
            _normalize_datetime_bound(end, is_end=True),
        ),
        "limit": min(page_limit, effective_limit),
    }
    if collections:
        body["collections"] = list(collections)
    if cloud_ceiling is not None:
        body["query"] = {"eo:cloud_cover": {"lte": cloud_ceiling}}
    if sort_spec is not None:
        body["sortby"] = sort_spec

    method = "POST"
    url = _search_url(api_url)
    request_body: Optional[Dict[str, Any]] = body
    catalog_origin = _origin(url)
    catalog_label = _origin_label(catalog_origin)
    max_pages = math.ceil(effective_limit / page_limit) + 2
    sent: Set[Tuple[str, str, str]] = set()
    pages = 0

    items: List[StacItem] = []
    seen_features = 0
    number_matched: Optional[int] = None
    truncated = False
    owns_client = http is None
    client = http if http is not None else HttpClient()
    try:
        while True:
            sent.add(_request_key(method, url, request_body))
            pages += 1
            if method == "POST":
                response = await client.post(url, json=request_body)
            else:
                response = await client.get(url)
            _raise_for_status(response, url=url)

            payload = _parse_json(response)
            features = payload.get("features", [])
            if not isinstance(features, list):
                features = []
            seen_features += len(features)
            matched = _number_matched(payload)
            if number_matched is None and matched is not None:
                number_matched = matched

            before = len(items)
            consumed = 0
            for feature in features:
                if len(items) >= effective_limit:
                    break
                consumed += 1
                item = _feature_to_item(feature, query_bbox=validated_bbox)
                if item is not None:
                    items.append(item)

            if len(items) >= effective_limit:
                # Stopped by ``limit``: say whether more items matched.
                if consumed < len(features):
                    truncated = True
                elif number_matched is not None:
                    truncated = number_matched > seen_features
                else:
                    truncated = (
                        _next_request(payload, current_body=request_body) is not None
                    )
                break
            if not features:
                break
            if len(items) == before:
                # A page that adds no items (e.g. features without ids) ends
                # the search instead of paging on.
                break
            requested = _requested_page_limit(method, url, request_body)
            if requested is not None and len(features) < requested:
                break
            if matched is not None and seen_features >= matched:
                break
            following = _next_request(payload, current_body=request_body)
            if following is None:
                break
            next_method, href, next_body = following
            try:
                next_url = str(httpx.URL(url).join(href))
                next_origin = _origin(next_url)
            except (httpx.InvalidURL, ValueError, TypeError) as exc:
                raise UpstreamError(
                    "%s returned a malformed next link, so the search stopped "
                    "after %d of %d items" % (catalog_label, len(items), effective_limit),
                    source=catalog_origin[1],
                    detail={"catalog_origin": catalog_label, "items_collected": len(items)},
                ) from exc
            if next_origin != catalog_origin:
                next_label = _origin_label(next_origin)
                raise UpstreamError(
                    f"{catalog_label} returned a next link to {next_label}; geo-stac "
                    "follows next links only on the catalog's own scheme, host and "
                    f"port, so the search stopped after {len(items)} of "
                    f"{effective_limit} items",
                    source=catalog_origin[1],
                    detail={
                        "catalog_origin": catalog_label,
                        "next_origin": next_label,
                        "items_collected": len(items),
                    },
                )
            if _request_key(next_method, next_url, next_body) in sent:
                break
            if pages >= max_pages:
                raise UpstreamError(
                    f"{catalog_label} kept returning next links: paging stopped "
                    f"after {pages} pages with {len(items)} of {effective_limit} items",
                    source=catalog_origin[1],
                    detail={"pages": pages, "items_collected": len(items)},
                )
            method, url, request_body = next_method, next_url, next_body
    finally:
        if owns_client:
            await client.aclose()

    returned: List[Union[StacItem, StacItemSummary]]
    if want_summary:
        returned = [_summarize(item, asset_keys or []) for item in items]
    elif asset_keys is not None:
        returned = [
            item.model_copy(update={"assets": _select_assets(item.assets, asset_keys)})
            for item in items
        ]
    else:
        returned = list(items)
    return StacItemSearchResult(
        number_matched=number_matched,
        returned=len(returned),
        truncated=truncated,
        items=returned,
    )


def _origin(url: str) -> Tuple[str, str, int]:
    """``(scheme, host, port)`` of ``url``; the port defaults to 443/80."""
    parsed = httpx.URL(url)
    scheme = parsed.scheme.lower()
    port = parsed.port
    if port is None:
        port = 443 if scheme == "https" else 80
    return scheme, parsed.host.lower(), port


def _origin_label(origin: Tuple[str, str, int]) -> str:
    """``scheme://host``, plus ``:port`` when it is not the scheme's default."""
    scheme, host, port = origin
    shown = "[%s]" % host if ":" in host else host
    default = 443 if scheme == "https" else 80
    if port == default:
        return "%s://%s" % (scheme, shown)
    return "%s://%s:%d" % (scheme, shown, port)


def _request_key(
    method: str, url: str, body: Optional[Dict[str, Any]]
) -> Tuple[str, str, str]:
    """A hashable identity of a page request: method, URL and canonical body."""
    if body is None:
        canonical = ""
    else:
        canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), default=str)
    return method, url, canonical


def _next_request(
    payload: Dict[str, Any], *, current_body: Optional[Dict[str, Any]]
) -> Optional[Tuple[str, str, Optional[Dict[str, Any]]]]:
    """Return ``(method, href, body)`` for a search page's ``rel="next"`` link.

    Follows the STAC API item-search paging link: ``method`` defaults to GET;
    a POST link sends its ``body`` unchanged when ``merge`` is false (the
    default) and merges it into ``current_body`` when ``merge`` is true.
    Returns ``None`` when there is no usable next link.
    """
    for link in payload.get("links", []) or []:
        if not isinstance(link, dict) or link.get("rel") != "next":
            continue
        href = link.get("href")
        if not isinstance(href, str) or not href:
            continue
        method = str(link.get("method") or "GET").upper()
        if method == "GET":
            return "GET", href, None
        if method == "POST":
            link_body = link.get("body")
            if not isinstance(link_body, dict):
                link_body = {}
            if link.get("merge") is True:
                return "POST", href, {**(current_body or {}), **link_body}
            return "POST", href, dict(link_body)
    return None


def _requested_page_limit(
    method: str, url: str, body: Optional[Dict[str, Any]]
) -> Optional[int]:
    """The ``limit`` a page request asked for (POST body or GET query), if known."""
    raw: Any = None
    if method == "POST" and isinstance(body, dict):
        raw = body.get("limit")
    elif method == "GET":
        import httpx

        raw = httpx.URL(url).params.get("limit")
        if isinstance(raw, str) and raw.isdigit():
            raw = int(raw)
    if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0:
        return raw
    return None


def _number_matched(payload: Dict[str, Any]) -> Optional[int]:
    """The search's total match count (``numberMatched`` or ``context.matched``)."""
    raw = payload.get("numberMatched")
    if not isinstance(raw, int) or isinstance(raw, bool):
        context = payload.get("context")
        raw = context.get("matched") if isinstance(context, dict) else None
    if isinstance(raw, int) and not isinstance(raw, bool):
        return raw
    return None


def _select_assets(
    item_assets: Dict[str, Dict[str, Any]], keys: List[str]
) -> Dict[str, Dict[str, Any]]:
    """The item's assets for ``keys``, in the requested order; missing keys skipped."""
    return {key: item_assets[key] for key in keys if key in item_assets}


def _summarize(item: StacItem, asset_keys: List[str]) -> StacItemSummary:
    """Project a full :class:`StacItem` onto a :class:`StacItemSummary`."""
    props = item.properties or {}
    cloud = props.get("eo:cloud_cover")
    if isinstance(cloud, bool) or not isinstance(cloud, (int, float)):
        cloud = None
    boa = props.get("earthsearch:boa_offset_applied")
    if not isinstance(boa, bool):
        boa = None
    hrefs: Dict[str, str] = {}
    for key, asset in _select_assets(item.assets, asset_keys).items():
        href = asset.get("href") if isinstance(asset, dict) else None
        if isinstance(href, str) and href:
            hrefs[key] = href
    w, s, e, n = item.bbox
    return StacItemSummary(
        id=item.id,
        datetime=item.datetime,
        cloud_cover=cloud,
        bbox=(round(w, 4), round(s, 4), round(e, 4), round(n, 4)),
        mgrs_tile=_extract_tile(item),
        boa_offset_applied=boa,
        hrefs=hrefs,
    )


class StacSourceStatus(BaseModel):
    """Per-source outcome in a federated :func:`stac_search_multi` result.

    ``status`` is ``"ok"`` (the source responded; ``count`` items contributed)
    or ``"error"`` (the source was unavailable; ``error``/``category`` describe
    the taxonomy-classified failure). For an ``ok`` source, ``number_matched``
    is the catalog's match count (``None`` when it reports none) and
    ``truncated`` says whether ``limit`` stopped that catalog's search while
    more items matched. Graceful degradation: a failed source does
    not fail the whole search - it is reported here and the search is marked
    ``partial``.
    """

    name: str
    url: str
    status: str
    count: int = 0
    number_matched: Optional[int] = None
    truncated: bool = False
    error: Optional[str] = None
    category: Optional[str] = None


class StacSearchResult(BaseModel):
    """The result of a federated STAC search across multiple catalogs.

    ``items`` are the merged, de-duplicated matches (capped at the limit);
    ``returned`` is their number; ``truncated`` is ``True`` when more matches
    exist than were returned, because the merge stopped at ``limit`` or a
    catalog's own search did; ``sources`` reports each queried catalog's
    outcome; ``partial`` is ``True`` when **any** source failed, so callers can
    tell a complete result from a degraded one (Requirement 7.11-style graceful
    degradation with provenance). The counts come before ``items`` so that a
    preview of a large result still shows them.
    """

    returned: int = 0
    truncated: bool = False
    partial: bool = False
    sources: List[StacSourceStatus] = Field(default_factory=list)
    items: List[StacItem] = Field(default_factory=list)


#: Accepted de-duplication modes for :func:`stac_search_multi`.
_DEDUPE_MODES = ("scene", "id")

#: MGRS tile token (e.g. ``10SEG``) - two digits then three uppercase letters.
_MGRS_RE = re.compile(r"(\d{2}[A-Z]{3})")

#: STAC property keys that may directly carry an MGRS tile, in priority order.
_TILE_PROP_KEYS = ("s2:mgrs_tile", "sentinel:grid_square", "grid:code")


def _normalize_instant(value: str) -> Optional[str]:
    """Normalize an ISO-8601 timestamp to whole-second UTC, or ``None``.

    Collapses sub-second and timezone-format differences (e.g.
    ``...:29.024000Z`` vs ``...:29.024Z``) so the *same* acquisition instant
    reported by different catalogs yields an identical key. Returns ``None`` for
    an unparseable or interval value (so it never forces a false match).
    """
    text = (value or "").strip()
    if not text or "/" in text:
        return None
    iso = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        parsed = datetime.fromisoformat(iso)
    except ValueError:
        return None
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(timezone.utc)
    return parsed.strftime("%Y-%m-%dT%H:%M:%S")


def _extract_tile(item: "StacItem") -> Optional[str]:
    """Extract an MGRS tile id (e.g. ``10SEG``) for ``item``, or ``None``.

    Tries well-known STAC tile properties first, then the discrete MGRS
    components, then falls back to scanning the item id. Returns ``None`` when
    no MGRS tile can be identified (e.g. a non-Sentinel-2 product), so the
    caller declines to scene-merge rather than risk a wrong match.
    """
    props = item.properties or {}
    for key in _TILE_PROP_KEYS:
        raw = props.get(key)
        if isinstance(raw, str):
            match = _MGRS_RE.search(raw)
            if match:
                return match.group(1)
    # Discrete MGRS components (utm zone + latitude band + grid square).
    for prefix in ("mgrs", "sentinel"):
        zone = props.get("%s:utm_zone" % prefix)
        band = props.get("%s:latitude_band" % prefix)
        square = props.get("%s:grid_square" % prefix)
        if zone is not None and band and square:
            try:
                token = "%02d%s%s" % (int(zone), str(band), str(square))
            except (ValueError, TypeError, OverflowError):
                # A malformed upstream zone ("x", NaN, inf, a list) is skipped.
                continue
            if _MGRS_RE.fullmatch(token):
                return token
    match = _MGRS_RE.search(item.id or "")
    return match.group(1) if match else None


def _scene_key(item: "StacItem") -> Optional[str]:
    """Return a cross-catalog scene identity for ``item``, or ``None``.

    The identity is the acquisition instant (whole-second UTC) plus the MGRS
    tile. Both must be present, so distinct tiles from one overpass (which share
    a datetime) stay distinct, while the same physical granule published by
    different catalogs under different ids collapses to one. When either part is
    missing the function returns ``None`` and the caller falls back to id-based
    de-duplication (never an over-merge).
    """
    instant = _normalize_instant(item.datetime)
    if instant is None:
        return None
    tile = _extract_tile(item)
    if not tile:
        return None
    return "%s|%s" % (instant, tile)


async def stac_search_multi(
    *,
    bbox: Tuple[float, float, float, float],
    datetime_range: Tuple[str, str],
    collections: Optional[List[str]] = None,
    limit: int = DEFAULT_LIMIT,
    http: Optional[HttpClient] = None,
    endpoints: Optional[Dict[str, str]] = None,
    dedupe: str = "scene",
) -> StacSearchResult:
    """Search several STAC catalogs concurrently and merge the results.

    Queries each configured endpoint (Earth Search, Planetary Computer,
    CMR-STAC, Copernicus, USGS by default) in parallel through the shared
    :class:`HttpClient`, each one paged by :func:`stac_search` up to ``limit``
    (default :data:`DEFAULT_LIMIT`, 100; at most :data:`MAX_ITEMS`), then
    **round-robin merges** the matching items - taking
    one item from each responding catalog in turn - de-duplicating and stopping
    at ``limit``. Round-robin (rather than filling in source order) ensures every
    reachable catalog is represented under a small ``limit``, instead of the
    first catalog consuming the whole quota. Each source's outcome is reported in
    ``sources`` (with the count it contributed); a source that is unreachable or
    errors does **not** fail the whole search - it is recorded and the result is
    marked ``partial`` (graceful degradation). Inputs are validated once up
    front, so a malformed bbox/datetime/limit or an unknown ``dedupe`` raises a
    ``ValidationError`` before any network call (Requirement 7.12).

    ``dedupe`` controls cross-catalog de-duplication:

    * ``"scene"`` (default) - collapse the *same physical scene* served by
      multiple catalogs under different id schemes (e.g. one Sentinel-2 granule
      on Earth Search, Planetary Computer, and Copernicus) into a single item,
      using a conservative identity of acquisition instant + MGRS tile. An item
      with no derivable scene identity falls back to id de-duplication, so
      distinct scenes are never merged.
    * ``"id"`` - de-duplicate only by exact STAC item ``id``, keeping each
      catalog's copy of a scene (useful when the per-catalog asset variants -
      e.g. COG vs JP2 - matter).
    """
    # Validate once up front so bad input fails fast (not five identical errors).
    _validate_bbox(bbox)
    _validate_datetime_range(datetime_range)
    effective_limit = _validate_and_cap_limit(limit)
    if dedupe not in _DEDUPE_MODES:
        raise ValidationError(
            "dedupe must be one of: %s" % ", ".join(_DEDUPE_MODES),
            source=_SOURCE,
            detail={"parameter": "dedupe", "supported": list(_DEDUPE_MODES)},
        )

    targets = dict(endpoints) if endpoints is not None else dict(KNOWN_STAC_ENDPOINTS)

    owns_client = http is None
    client = http if http is not None else HttpClient()

    async def _one(name: str, url: str):
        try:
            found = await stac_search_result(
                bbox=bbox,
                datetime_range=datetime_range,
                collections=collections,
                limit=effective_limit,
                http=client,
                api_url=url,
            )
            return name, url, found, None
        except GeoError as exc:
            return name, url, None, exc

    try:
        results = await asyncio.gather(
            *(_one(name, url) for name, url in targets.items())
        )
    finally:
        if owns_client:
            await client.aclose()

    merged: List[StacItem] = []
    seen_ids: set = set()
    seen_scenes: set = set()
    sources: List[StacSourceStatus] = []
    partial = False

    def _is_duplicate(it: StacItem) -> bool:
        """A duplicate if the id was already taken, or (scene mode) its scene
        identity matches one already merged."""
        if it.id in seen_ids:
            return True
        if dedupe == "scene":
            key = _scene_key(it)
            if key is not None and key in seen_scenes:
                return True
        return False

    def _record(it: StacItem) -> None:
        seen_ids.add(it.id)
        if dedupe == "scene":
            key = _scene_key(it)
            if key is not None:
                seen_scenes.add(key)

    # First pass: record per-source outcomes (and mark failures partial), and
    # collect each ok source's items as a queue for the round-robin merge.
    ok_queues: List[Tuple[str, List[StacItem]]] = []
    found_by_name: Dict[str, StacItemSearchResult] = {}
    for name, url, found, exc in results:
        if exc is not None:
            partial = True
            sources.append(
                StacSourceStatus(
                    name=name,
                    url=url,
                    status="error",
                    error=str(exc),
                    category=exc.category.value,
                )
            )
        else:
            found_by_name[name] = found
            ok_queues.append((name, list(found.items)))

    # Round-robin merge: take one item from each ok source in turn, so every
    # reachable catalog is represented under a small ``limit`` rather than the
    # first catalog (in arbitrary source order) filling the whole quota. Items
    # already seen (by id, or by scene identity in ``"scene"`` mode) are
    # skipped; the merge stops at the limit. The per-source ``count`` reflects
    # how many of that source's items actually made it into the merged set.
    contributed: Dict[str, int] = {name: 0 for name, _ in ok_queues}
    cursors = {name: 0 for name, _ in ok_queues}
    while len(merged) < effective_limit:
        advanced = False
        for name, queue in ok_queues:
            if len(merged) >= effective_limit:
                break
            idx = cursors[name]
            # Skip past any already-seen items for this source this round.
            while idx < len(queue) and _is_duplicate(queue[idx]):
                idx += 1
            if idx >= len(queue):
                cursors[name] = idx
                continue
            item = queue[idx]
            cursors[name] = idx + 1
            advanced = True
            _record(item)
            merged.append(item)
            contributed[name] += 1
        if not advanced:
            break  # every source exhausted

    # The merge cut the result if any source still holds an item that is not a
    # duplicate of one already merged.
    merge_cut = any(
        not _is_duplicate(item)
        for name, queue in ok_queues
        for item in queue[cursors[name]:]
    )
    source_cut = False
    for name, _ in ok_queues:
        url = next(u for n, u, _f, _e in results if n == name)
        found = found_by_name[name]
        source_cut = source_cut or found.truncated
        sources.append(
            StacSourceStatus(
                name=name,
                url=url,
                status="ok",
                count=contributed[name],
                number_matched=found.number_matched,
                truncated=found.truncated,
            )
        )

    # Preserve the configured source order in the provenance list.
    order = {name: i for i, name in enumerate(targets)}
    sources.sort(key=lambda s: order.get(s.name, len(order)))

    return StacSearchResult(
        returned=len(merged),
        truncated=merge_cut or source_cut,
        partial=partial,
        sources=sources,
        items=merged,
    )


class CollectionInfo(BaseModel):
    """A summary of one STAC collection (what a catalog lets you request).

    Carries the ``id`` you pass to ``stac_search``'s ``collections``, a
    human ``title``/``description``, and the collection's spatial + temporal
    extent so an agent can tell whether it covers the area/time of interest.
    """

    id: str
    title: Optional[str] = None
    description: Optional[str] = None
    #: ``(west, south, east, north)`` overall extent, when the catalog reports it.
    bbox: Optional[Tuple[float, float, float, float]] = None
    #: ``(start, end)`` ISO-8601 temporal extent (``end`` may be ``None`` = open).
    temporal_extent: Optional[Tuple[Optional[str], Optional[str]]] = None
    license: Optional[str] = None
    keywords: List[str] = Field(default_factory=list)


class CollectionList(BaseModel):
    """The result of :func:`list_collections` for one catalog.

    ``collections`` are the (optionally filtered) collection summaries, capped
    at :data:`MAX_COLLECTIONS`; ``returned`` is how many are included and
    ``truncated`` is ``True`` when the catalog has more than were returned.
    """

    catalog: str
    api_url: str
    returned: int
    truncated: bool = False
    collections: List[CollectionInfo] = Field(default_factory=list)


async def list_collections(
    *,
    catalog: Optional[str] = None,
    api_url: Optional[str] = None,
    query: Optional[str] = None,
    limit: int = 100,
    http: Optional[HttpClient] = None,
) -> CollectionList:
    """List the collections a STAC catalog offers (discover what to request).

    Answers "what data can I request here?" — the ids returned are exactly what
    ``stac_search``/``stac_search_multi`` accept in ``collections`` (needed for
    Planetary Computer and CMR-STAC, which return nothing without one).

    Parameters
    ----------
    catalog:
        A known catalog name (one of :data:`KNOWN_STAC_ENDPOINTS`:
        ``earth-search``, ``planetary-computer``, ``cmr-stac``, ``copernicus``,
        ``usgs``). Mutually exclusive with ``api_url``.
    api_url:
        A STAC API root to list instead of a known catalog.
    query:
        Optional case-insensitive substring; keeps only collections whose id,
        title, or keywords contain it (e.g. ``"sentinel"``, ``"landsat"``).
    limit:
        Max collections to return (1..:data:`MAX_COLLECTIONS`, default 100).
    http:
        Optional shared :class:`~geo_common.http.HttpClient`.

    Returns
    -------
    CollectionList
        The catalog's collection summaries (id/title/description/extent),
        filtered by ``query`` and capped at ``limit``. Paging stops on an
        empty page or a next URL already fetched, and after
        :data:`MAX_COLLECTION_PAGES` (50) pages with ``truncated=True`` when a
        next link remains. A 4xx error quotes the catalog's text only for a
        :data:`KNOWN_STAC_ENDPOINTS` host; any other host gets the status only.

    Raises
    ------
    ValidationError
        For an unknown ``catalog``, both/neither of ``catalog``/``api_url``, or
        a non-positive ``limit`` (before any network call).
    """
    if catalog is not None and api_url is not None:
        raise ValidationError(
            "provide either catalog or api_url, not both",
            source=_SOURCE,
            detail={"parameter": "catalog"},
        )
    if catalog is not None:
        if catalog not in KNOWN_STAC_ENDPOINTS:
            raise ValidationError(
                "unknown catalog %r; choose one of: %s"
                % (catalog, ", ".join(sorted(KNOWN_STAC_ENDPOINTS))),
                source=_SOURCE,
                detail={"parameter": "catalog", "known": sorted(KNOWN_STAC_ENDPOINTS)},
            )
        resolved_url = KNOWN_STAC_ENDPOINTS[catalog]
        catalog_name = catalog
    else:
        resolved_url = api_url if api_url is not None else DEFAULT_STAC_API_URL
        catalog_name = _host_label(resolved_url)

    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValidationError(
            "limit must be a positive integer",
            source=_SOURCE,
            detail={"parameter": "limit"},
        )
    effective_limit = min(limit, MAX_COLLECTIONS)
    needle = query.strip().lower() if isinstance(query, str) and query.strip() else None

    owns_client = http is None
    client = http if http is not None else HttpClient()
    collected: List[CollectionInfo] = []
    truncated = False
    try:
        url: Optional[str] = _collections_url(resolved_url)
        scanned = 0
        pages = 0
        visited: Set[str] = set()
        while url is not None and scanned < MAX_COLLECTIONS:
            visited.add(url)
            pages += 1
            response = await client.get(url)
            _raise_for_status(response, url=url, quote_body=_is_known_catalog(url))
            payload = _parse_json(response)
            raw = payload.get("collections")
            if not isinstance(raw, list) or not raw:
                break
            for entry in raw:
                scanned += 1
                info = _collection_info(entry)
                if info is None or not _matches_query(info, needle):
                    continue
                if len(collected) >= effective_limit:
                    truncated = True
                    break
                collected.append(info)
            if truncated:
                break
            url = _next_link(payload)
            if url is None or url in visited:
                break
            if pages >= MAX_COLLECTION_PAGES:
                truncated = True
                break
    finally:
        if owns_client:
            await client.aclose()

    return CollectionList(
        catalog=catalog_name,
        api_url=resolved_url,
        returned=len(collected),
        truncated=truncated,
        collections=collected,
    )


def _collections_url(api_url: str) -> str:
    """Build the STAC ``/collections`` URL from a STAC API root."""
    root = api_url.rstrip("/")
    if root.endswith("/collections"):
        return root
    return f"{root}/collections"


def _next_link(payload: Dict[str, Any]) -> Optional[str]:
    """Return the ``rel="next"`` pagination href from a STAC response, if any."""
    for link in payload.get("links", []) or []:
        if isinstance(link, dict) and link.get("rel") == "next":
            href = link.get("href")
            if isinstance(href, str) and href:
                return href
    return None


def _is_known_catalog(url: str) -> bool:
    """Whether ``url``'s host is one of :data:`KNOWN_STAC_ENDPOINTS`' hosts."""
    try:
        return httpx.URL(url).host in _KNOWN_CATALOG_HOSTS
    except Exception:  # pragma: no cover - defensive; malformed URL
        return False


def _host_label(url: str) -> str:
    """A secret-free catalog label from an api_url (its host), or the url."""
    try:
        import httpx

        return httpx.URL(url).host or url
    except Exception:  # pragma: no cover - defensive
        return url


def _matches_query(info: "CollectionInfo", needle: Optional[str]) -> bool:
    """Case-insensitive substring match over id/title/keywords, or all if none."""
    if needle is None:
        return True
    haystack = " ".join(
        [info.id, info.title or "", " ".join(info.keywords)]
    ).lower()
    return needle in haystack


def _collection_info(entry: Any) -> Optional["CollectionInfo"]:
    """Convert a STAC collection dict into a :class:`CollectionInfo`, or None."""
    if not isinstance(entry, dict):
        return None
    cid = entry.get("id")
    if not isinstance(cid, str) or not cid:
        return None

    desc = entry.get("description")
    if isinstance(desc, str) and len(desc) > 300:
        desc = desc[:297] + "..."

    bbox = None
    temporal = None
    extent = entry.get("extent")
    if isinstance(extent, dict):
        spatial = extent.get("spatial")
        if isinstance(spatial, dict):
            boxes = spatial.get("bbox")
            if isinstance(boxes, list) and boxes and isinstance(boxes[0], list):
                b = [v for v in boxes[0] if isinstance(v, (int, float)) and not isinstance(v, bool)]
                if len(b) == 4:
                    bbox = (b[0], b[1], b[2], b[3])
                elif len(b) == 6:
                    bbox = (b[0], b[1], b[3], b[4])
        temporal_ext = extent.get("temporal")
        if isinstance(temporal_ext, dict):
            intervals = temporal_ext.get("interval")
            if isinstance(intervals, list) and intervals and isinstance(intervals[0], list):
                iv = intervals[0]
                start = iv[0] if len(iv) >= 1 and isinstance(iv[0], str) else None
                end = iv[1] if len(iv) >= 2 and isinstance(iv[1], str) else None
                temporal = (start, end)

    keywords = entry.get("keywords")
    keywords = [k for k in keywords if isinstance(k, str)] if isinstance(keywords, list) else []

    return CollectionInfo(
        id=cid,
        title=entry.get("title") if isinstance(entry.get("title"), str) else None,
        description=desc if isinstance(desc, str) else None,
        bbox=bbox,
        temporal_extent=temporal,
        license=entry.get("license") if isinstance(entry.get("license"), str) else None,
        keywords=keywords,
    )


# ---------------------------------------------------------------------------
# Validation helpers (Requirement 7.12)
# ---------------------------------------------------------------------------


def _validate_bbox(
    bbox: Sequence[float],
) -> Tuple[float, float, float, float]:
    """Validate a ``(west, south, east, north)`` bbox (Requirement 7.12).

    Raises :class:`ValidationError` naming ``bbox`` for any malformed shape,
    non-finite value, out-of-range coordinate, or inverted extent.
    """
    if isinstance(bbox, (str, bytes)) or not isinstance(bbox, Sequence):
        raise ValidationError(
            "bbox must be a sequence of four numbers (west, south, east, north)",
            source=_SOURCE,
            detail={"parameter": "bbox"},
        )
    if len(bbox) != 4:
        raise ValidationError(
            "bbox must contain exactly four values (west, south, east, north), "
            f"got {len(bbox)}",
            source=_SOURCE,
            detail={"parameter": "bbox"},
        )

    coords: List[float] = []
    for name, value in zip(("west", "south", "east", "north"), bbox):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValidationError(
                f"bbox component {name!r} must be a number",
                source=_SOURCE,
                detail={"parameter": "bbox"},
            )
        fvalue = float(value)
        if not math.isfinite(fvalue):
            raise ValidationError(
                f"bbox component {name!r} must be finite",
                source=_SOURCE,
                detail={"parameter": "bbox"},
            )
        coords.append(fvalue)

    west, south, east, north = coords
    if not (-180.0 <= west <= 180.0 and -180.0 <= east <= 180.0):
        raise ValidationError(
            "bbox longitudes must be within [-180, 180]",
            source=_SOURCE,
            detail={"parameter": "bbox"},
        )
    if not (-90.0 <= south <= 90.0 and -90.0 <= north <= 90.0):
        raise ValidationError(
            "bbox latitudes must be within [-90, 90]",
            source=_SOURCE,
            detail={"parameter": "bbox"},
        )
    if west > east:
        raise ValidationError(
            "bbox west must not be greater than east",
            source=_SOURCE,
            detail={"parameter": "bbox"},
        )
    if south > north:
        raise ValidationError(
            "bbox south must not be greater than north",
            source=_SOURCE,
            detail={"parameter": "bbox"},
        )
    return west, south, east, north


def _validate_datetime_range(
    datetime_range: Sequence[str],
) -> Tuple[str, str]:
    """Validate a ``(start, end)`` ISO-8601 range (Requirement 7.12).

    Raises :class:`ValidationError` naming ``datetime_range`` for a malformed
    pair, an unparseable timestamp, or a ``start`` later than ``end``.
    """
    if (
        isinstance(datetime_range, (str, bytes))
        or not isinstance(datetime_range, Sequence)
        or len(datetime_range) != 2
    ):
        raise ValidationError(
            "datetime_range must be a (start, end) pair of ISO-8601 timestamps",
            source=_SOURCE,
            detail={"parameter": "datetime_range"},
        )

    start_raw, end_raw = datetime_range
    start_dt = _parse_iso(start_raw, field="start")
    end_dt = _parse_iso(end_raw, field="end")
    if start_dt > end_dt:
        raise ValidationError(
            "datetime_range start must not be later than end",
            source=_SOURCE,
            detail={"parameter": "datetime_range"},
        )
    return str(start_raw), str(end_raw)


def _parse_iso(value: Any, *, field: str) -> datetime:
    """Parse an ISO-8601 timestamp, tolerating a trailing ``Z`` (UTC)."""
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(
            f"datetime_range {field} must be a non-empty ISO-8601 string",
            source=_SOURCE,
            detail={"parameter": "datetime_range"},
        )
    text = value.strip()
    normalized = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        return datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ValidationError(
            f"datetime_range {field} is not a valid ISO-8601 timestamp: {text!r}",
            source=_SOURCE,
            detail={"parameter": "datetime_range"},
        ) from exc


def _validate_and_cap_limit(limit: int) -> int:
    """Validate ``limit`` and clamp it to :data:`MAX_ITEMS` (Req 7.1, 7.12)."""
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise ValidationError(
            "limit must be an integer",
            source=_SOURCE,
            detail={"parameter": "limit"},
        )
    if limit < 1:
        raise ValidationError(
            "limit must be a positive integer",
            source=_SOURCE,
            detail={"parameter": "limit"},
        )
    return min(limit, MAX_ITEMS)


def _validate_max_cloud_coverage(value: Any) -> Optional[float]:
    """Validate optional ``max_cloud_coverage`` as a percentage in ``[0, 100]``.

    Same rules and messages as ``geo-commercial-imagery``'s parameter of the
    same name.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(
            "max_cloud_coverage must be a number between 0 and 100",
            source=_SOURCE,
            detail={"parameter": "max_cloud_coverage"},
        )
    fvalue = float(value)
    if not math.isfinite(fvalue) or not (0.0 <= fvalue <= 100.0):
        raise ValidationError(
            "max_cloud_coverage must be between 0 and 100",
            source=_SOURCE,
            detail={"parameter": "max_cloud_coverage"},
        )
    return fvalue


#: A sort field name: STAC property names such as ``eo:cloud_cover`` or
#: ``properties.datetime``.
_SORT_FIELD_RE = re.compile(r"^[A-Za-z0-9_.:\-]+$")

#: Top-level item fields a STAC API sorts on without the ``properties.`` prefix.
_TOP_LEVEL_SORT_FIELDS = ("id", "collection")


def _parse_sortby(value: Any) -> Optional[List[Dict[str, str]]]:
    """Map the agent-facing ``sortby`` string to the STAC POST ``sortby`` list.

    ``"eo:cloud_cover,-datetime"`` becomes
    ``[{"field": "properties.eo:cloud_cover", "direction": "asc"},
    {"field": "properties.datetime", "direction": "desc"}]``. ``id`` and
    ``collection`` pass through, ``properties.<name>`` is kept, and any other
    name gets the ``properties.`` prefix (Earth Search answers HTTP 400 for an
    unprefixed property name).
    """
    if value is None:
        return None
    hint = "e.g. 'eo:cloud_cover' or '-datetime'"
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(
            "sortby must be a non-empty string of comma-separated field names, %s"
            % hint,
            source=_SOURCE,
            detail={"parameter": "sortby"},
        )
    spec: List[Dict[str, str]] = []
    for part in value.split(","):
        token = part.strip()
        direction = "asc"
        if token[:1] in ("-", "+"):
            direction = "desc" if token[0] == "-" else "asc"
            token = token[1:].strip()
        if not token:
            raise ValidationError(
                "sortby has an empty field name in %r, %s" % (value, hint),
                source=_SOURCE,
                detail={"parameter": "sortby"},
            )
        if not _SORT_FIELD_RE.match(token):
            raise ValidationError(
                "sortby field %r is not a valid field name, %s" % (token, hint),
                source=_SOURCE,
                detail={"parameter": "sortby"},
            )
        if token not in _TOP_LEVEL_SORT_FIELDS and not token.startswith("properties."):
            token = "properties." + token
        spec.append({"field": token, "direction": direction})
    return spec


def _validate_summary(value: Any) -> bool:
    """Validate ``summary`` as a boolean."""
    if not isinstance(value, bool):
        raise ValidationError(
            "summary must be true or false",
            source=_SOURCE,
            detail={"parameter": "summary"},
        )
    return value


def _validate_assets(value: Any) -> Optional[List[str]]:
    """Validate optional ``assets`` as a list of non-empty asset-key strings."""
    if value is None:
        return None
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ValidationError(
            "assets must be a list of asset keys, e.g. ['red', 'nir', 'scl']",
            source=_SOURCE,
            detail={"parameter": "assets"},
        )
    keys: List[str] = []
    for key in value:
        if not isinstance(key, str) or not key.strip():
            raise ValidationError(
                "assets must contain only non-empty asset-key strings",
                source=_SOURCE,
                detail={"parameter": "assets"},
            )
        keys.append(key.strip())
    return keys


def _validate_page_size(value: Any) -> int:
    """Validate the internal ``page_size`` as an integer in ``1..PAGE_SIZE_MAX``."""
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not (1 <= value <= PAGE_SIZE_MAX)
    ):
        raise ValidationError(
            "page_size must be an integer between 1 and %d" % PAGE_SIZE_MAX,
            source=_SOURCE,
            detail={"parameter": "page_size"},
        )
    return value


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------


#: Most characters of an upstream error description carried into a message.
_UPSTREAM_DESCRIPTION_MAX = 300


def _raise_for_status(response: Any, *, url: str, quote_body: bool = True) -> None:
    """Raise a taxonomy error for an HTTP 4xx STAC response.

    The shared :class:`~geo_common.http.HttpClient` returns 4xx responses other
    than 401, 403 and 429 to the caller. Reading ``features`` from such an
    error body would turn a rejected request into an empty result, so this
    maps them: 400 and 422 -> :class:`ValidationError`, 404 ->
    :class:`NotFoundError`, any other status >= 400 -> :class:`UpstreamError`.
    With ``quote_body`` (the default) the message carries the status and up to
    300 printable characters of the catalog's
    ``description``/``detail``/``message``/``code``; without it, only the host
    and status.
    """
    status = getattr(response, "status_code", 200)
    if not isinstance(status, int) or status < 400:
        return
    host = _host_label(url)
    description = _upstream_description(response) if quote_body else ""
    message = "%s rejected the request with HTTP %d" % (host, status)
    if description:
        message = "%s: %s" % (message, description)
    detail = {"status_code": status, "url": url}
    if status in (400, 422):
        raise ValidationError(
            message, source=host, detail=detail, original=description or None
        )
    if status == 404:
        raise NotFoundError(
            message, source=host, detail=detail, original=description or None
        )
    raise UpstreamError(
        message, source=host, detail=detail, original=description or None
    )


def _upstream_description(response: Any) -> str:
    """The catalog's error text from a 4xx body: printable, at most 300 characters."""
    text = ""
    try:
        payload = response.json()
    except Exception:  # noqa: BLE001 - non-JSON error body
        payload = None
    if isinstance(payload, dict):
        for key in ("description", "detail", "message", "code"):
            value = payload.get(key)
            if value:
                text = value if isinstance(value, str) else str(value)
                break
    if not text:
        try:
            text = response.text or ""
        except Exception:  # noqa: BLE001 - undecodable body
            text = ""
    # Control, format (bidi overrides) and other non-printable characters
    # become spaces before the whitespace collapse.
    text = "".join(ch if ch.isprintable() else " " for ch in text)
    text = " ".join(text.split())
    if len(text) > _UPSTREAM_DESCRIPTION_MAX:
        text = text[: _UPSTREAM_DESCRIPTION_MAX - 3] + "..."
    return text


def _normalize_datetime_bound(value: str, *, is_end: bool) -> str:
    """Expand a date-only bound to a full RFC3339 timestamp for STAC search.

    STAC APIs (e.g. Earth Search) match nothing for a bare date like
    ``"2024-01-01"`` - they expect full RFC3339 timestamps. A date-only bound is
    therefore expanded to span the whole day (``T00:00:00Z`` for the start,
    ``T23:59:59Z`` for the end) so a user passing plain dates still gets results
    rather than a silent empty response. Values that already carry a time
    component are returned unchanged.
    """
    text = value.strip()
    if "T" in text or " " in text:
        return text
    suffix = "T23:59:59Z" if is_end else "T00:00:00Z"
    return text + suffix


def _search_url(api_url: str) -> str:
    """Build the STAC ``/search`` URL from a STAC API root."""
    root = api_url.rstrip("/")
    if root.endswith("/search"):
        return root
    return f"{root}/search"


def _parse_json(response: Any) -> Dict[str, Any]:
    """Parse a STAC response body into a dict, tolerating odd payloads."""
    try:
        payload = response.json()
    except Exception:  # pragma: no cover - defensive; non-JSON upstream body
        return {}
    return payload if isinstance(payload, dict) else {}


def _feature_to_item(
    feature: Any, *, query_bbox: Tuple[float, float, float, float]
) -> Optional[StacItem]:
    """Convert a STAC feature dict into a :class:`StacItem`.

    Returns ``None`` for a structurally unusable feature so a single malformed
    record never breaks an otherwise valid response.
    """
    if not isinstance(feature, dict):
        return None
    item_id = feature.get("id")
    if not isinstance(item_id, str) or not item_id:
        return None

    properties = feature.get("properties")
    if not isinstance(properties, dict):
        properties = {}

    assets = feature.get("assets")
    if not isinstance(assets, dict):
        assets = {}

    item_datetime = _extract_datetime(properties)
    item_bbox = _extract_bbox(feature.get("bbox"), fallback=query_bbox)

    return StacItem(
        id=item_id,
        bbox=item_bbox,
        datetime=item_datetime,
        assets=assets,
        properties=properties,
    )


def _extract_datetime(properties: Dict[str, Any]) -> str:
    """Pick the item's temporal metadata from STAC ``properties``.

    Prefers ``datetime``; falls back to ``start_datetime`` for interval items.
    """
    for key in ("datetime", "start_datetime", "end_datetime"):
        value = properties.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


def _extract_bbox(
    raw: Any, *, fallback: Tuple[float, float, float, float]
) -> Tuple[float, float, float, float]:
    """Normalize a STAC bbox (4- or 6-element) to ``(w, s, e, n)``.

    Falls back to the query bbox when the item omits or malforms its own.
    """
    if isinstance(raw, (list, tuple)):
        nums = [float(v) for v in raw if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if len(raw) == 4 and len(nums) == 4:
            return nums[0], nums[1], nums[2], nums[3]
        if len(raw) == 6 and len(nums) == 6:
            # [west, south, min_elev, east, north, max_elev] -> drop elevation.
            return nums[0], nums[1], nums[3], nums[4]
    return fallback
