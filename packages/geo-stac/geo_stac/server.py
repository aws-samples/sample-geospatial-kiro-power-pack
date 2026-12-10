"""The ``geo-stac`` MCP server (Pillar A, MVP).

:class:`GeoStacServer` is the :class:`~geo_common.server.BaseGeoServer`
subclass for STAC catalog discovery. It owns the shared
:class:`~geo_common.http.HttpClient` and registers :func:`geo_stac.search.stac_search`
as an MCP tool, binding the shared client into each invocation so retry/backoff
and rate-limit handling are inherited from ``geo-common`` (Requirement 5).

This module also fulfils the catalog/credential/error contract for ``geo-stac``
(task 5.2):

* :meth:`GeoStacServer.catalog_entries` registers the ``stac_search`` capability
  in the Resource Catalog naming ``geo-stac`` as provider (Requirements 2.1,
  11.3).
* :meth:`GeoStacServer.required_credentials` declares the ``mcp.json`` keys the
  wrapped STAC sources can use - both Optional, since open access works without
  them (Requirement 16.1).
* :meth:`GeoStacServer.stac_search` routes every wrapped-source error through
  :meth:`GeoStacServer.map_error` and refines it onto the ``Error_Taxonomy``
  (Requirement 11.2): an unreachable / >30s source becomes an **availability**
  error identifying the source with no partial results (Requirement 7.11), and
  a missing/invalid proprietary credential becomes an **authentication** error
  naming the credential with no partial data (Requirement 7.8).
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from geo_common.errors import (
    AuthenticationError,
    GeoError,
    NetworkError,
)
from geo_common.http import HttpClient
from geo_common.models import (
    CatalogEntry,
    CredentialClassification,
    CredentialSpec,
    OpennessTier,
)
from geo_common.server import BaseGeoServer

from geo_stac._netguard import (
    AddressPolicy,
    GuardedAsyncTransport,
    positive_int_from_env,
)
from geo_stac.search import (
    DEFAULT_LIMIT,
    DEFAULT_STAC_API_URL,
    KNOWN_STAC_ENDPOINTS,
    CollectionList,
    StacItemSearchResult,
    StacSearchResult,
    list_collections,
    stac_search_result,
    stac_search_multi,
)

__all__ = [
    "DEFAULT_MAX_RESPONSE_BYTES",
    "GeoStacServer",
    "MAX_RESPONSE_BYTES_ENV",
    "main",
]

#: Operator setting for the largest decoded response body the default client
#: reads from a catalog.
MAX_RESPONSE_BYTES_ENV = "GEO_STAC_MAX_RESPONSE_BYTES"

#: 32 MiB. A 100-item Earth Search Sentinel-2 page is about 2.1 MB.
DEFAULT_MAX_RESPONSE_BYTES = 33_554_432


class GeoStacServer(BaseGeoServer):
    """STAC catalog-discovery server (Pillar A, MVP).

    Registers the ``stac_search`` tool, routing it through this server's shared
    :class:`~geo_common.http.HttpClient` so all outbound STAC API calls inherit
    the Power Pack's retry/backoff/rate-limit behavior, and maps every
    wrapped-source failure onto the shared ``Error_Taxonomy``.

    ``list_collections`` takes an agent-supplied ``api_url``, so the default
    client refuses hosts that are or resolve to loopback, link-local
    (including instance metadata), private or reserved addresses, checked
    against the address actually connected to. An operator who runs a catalog
    internally lists those hosts or networks in ``GEO_ALLOW_PRIVATE_HOSTS``.
    The default client also treats a response whose decoded body is larger
    than ``GEO_STAC_MAX_RESPONSE_BYTES`` (default 32 MiB) as an upstream
    error. A malformed value in either variable fails startup. An injected
    ``http`` client is used as given.
    """

    pillar = "A"
    server_name = "geo-stac"
    version = "0.5.0"

    #: ``geo-stac`` wraps open STAC APIs (Requirement 7.9 MVP). The two keys
    #: below are *Optional*: open access works without them, but configuring
    #: them unlocks higher rate limits / access-restricted collections. Both
    #: mirror ``bundle-manifest.json``'s ``geo-stac`` credential block.
    _CREDENTIAL_SPECS: Tuple[CredentialSpec, ...] = (
        CredentialSpec(
            source="Microsoft Planetary Computer",
            mcp_json_key="PC_SDK_SUBSCRIPTION_KEY",
            classification=CredentialClassification.OPTIONAL,
        ),
        CredentialSpec(
            source="NASA Earthdata / CMR-STAC",
            mcp_json_key="EARTHDATA_TOKEN",
            classification=CredentialClassification.OPTIONAL,
        ),
    )

    #: Maps a known credentialed STAC source host to the ``mcp.json`` key whose
    #: missing/invalid value an authentication failure should name (Req 7.8).
    _CREDENTIAL_KEY_BY_HOST = {
        "planetarycomputer.microsoft.com": "PC_SDK_SUBSCRIPTION_KEY",
        "planetarycomputer-staging.microsoft.com": "PC_SDK_SUBSCRIPTION_KEY",
        "cmr.earthdata.nasa.gov": "EARTHDATA_TOKEN",
    }

    def __init__(
        self,
        http: Optional[HttpClient] = None,
        *,
        api_url: str = DEFAULT_STAC_API_URL,
        max_response_bytes: Optional[int] = None,
    ) -> None:
        # Resolved first, so a malformed GEO_STAC_MAX_RESPONSE_BYTES or
        # GEO_ALLOW_PRIVATE_HOSTS fails the server at startup with a
        # ValidationError naming the variable.
        if max_response_bytes is None:
            max_response_bytes = positive_int_from_env(
                MAX_RESPONSE_BYTES_ENV,
                DEFAULT_MAX_RESPONSE_BYTES,
                source=self.server_name,
            )
        self.max_response_bytes = max_response_bytes
        if http is None:
            http = HttpClient(
                transport=GuardedAsyncTransport(
                    AddressPolicy.from_env(source=self.server_name),
                    source=self.server_name,
                    max_response_bytes=max_response_bytes,
                    limit_name=MAX_RESPONSE_BYTES_ENV,
                )
            )
        super().__init__(http=http)
        self.api_url = api_url
        self.register_tool("stac_search", self.stac_search)
        self.register_tool("stac_search_multi", self.stac_search_multi)
        self.register_tool("list_collections", self.list_collections)

    # ------------------------------------------------------------------
    # Catalog + credential declaration (Requirements 2.1, 11.3, 16.1)
    # ------------------------------------------------------------------

    def catalog_entries(self) -> List[CatalogEntry]:
        """Register ``geo-stac``'s capability in the Resource Catalog.

        Declares the ``stac_search`` capability with its pillar, description,
        and :class:`~geo_common.models.OpennessTier`, naming ``geo-stac`` as the
        provider (Requirements 2.1, 11.3). The wrapped STAC APIs (Earth Search,
        Planetary Computer, CMR-STAC, Copernicus, USGS) are open, so the entry
        is :attr:`~geo_common.models.OpennessTier.OPEN`.
        """
        return [
            CatalogEntry(
                name="stac_search",
                pillar=self.pillar,
                capability_description=(
                    "Search a STAC catalog (default Earth Search, or any "
                    "STAC-API endpoint) by bbox and datetime range, returning "
                    "items with asset references and spatio-temporal metadata. "
                    "Paged 100 per request; default limit 100, capped at 1,000. "
                    "Filter with max_cloud_coverage (0-100), order with sortby "
                    "(e.g. 'eo:cloud_cover'), and pass summary=true with "
                    "assets=[...] for compact results. Pass 'collections' to "
                    "scope the search; Planetary Computer and CMR-STAC return "
                    "nothing without it."
                ),
                openness_tier=OpennessTier.OPEN,
                provider_server=self.server_name,
            ),
            CatalogEntry(
                name="stac_search_multi",
                pillar=self.pillar,
                capability_description=(
                    "Federated STAC search across catalogs concurrently — Earth "
                    "Search + USGS (Landsat) answer bbox/datetime directly; "
                    "Planetary Computer and CMR-STAC (NASA LPCLOUD: HLS/MODIS) "
                    "need a 'collections' filter; Copernicus Data Space serves "
                    "Sentinel and CLMS land-monitoring products (pass "
                    "'collections'; its item ids and asset keys differ). Round-"
                    "robin merges + de-duplicates with per-source provenance and "
                    "graceful degradation (partial results when a source is "
                    "unavailable). Collection ids differ per catalog."
                ),
                openness_tier=OpennessTier.OPEN,
                provider_server=self.server_name,
            ),
            CatalogEntry(
                name="list_collections",
                pillar=self.pillar,
                capability_description=(
                    "Discover what a STAC catalog offers: list its collections "
                    "(id + title + description + spatial/temporal extent), "
                    "optionally filtered by a substring (e.g. 'sentinel'). The "
                    "ids are exactly what stac_search's 'collections' accepts — "
                    "call this to find the right collection for Planetary "
                    "Computer / CMR-STAC, which need a collections filter."
                ),
                openness_tier=OpennessTier.OPEN,
                provider_server=self.server_name,
            ),
        ]

    def required_credentials(self) -> List[CredentialSpec]:
        """Declare the ``mcp.json`` keys ``geo-stac``'s sources can use.

        Both are :attr:`~geo_common.models.CredentialClassification.OPTIONAL`:
        the wrapped STAC sources serve open data without a credential, so an
        absent key never blocks startup (Requirement 16.5).
        """
        return list(self._CREDENTIAL_SPECS)

    # ------------------------------------------------------------------
    # Tool entry point + error mapping (Requirements 7.8, 7.11, 11.2)
    # ------------------------------------------------------------------

    async def stac_search(
        self,
        *,
        bbox: Tuple[float, float, float, float],
        datetime_range: Tuple[str, str],
        collections: Optional[List[str]] = None,
        limit: int = DEFAULT_LIMIT,
        max_cloud_coverage: Optional[float] = None,
        sortby: Optional[str] = None,
        summary: bool = False,
        assets: Optional[List[str]] = None,
    ) -> StacItemSearchResult:
        """Search the configured STAC catalog (see :func:`geo_stac.search.stac_search`).

        ``bbox`` is ``(west, south, east, north)`` in EPSG:4326 degrees and
        ``datetime_range`` is ``(start, end)`` ISO-8601; a bare date covers the
        whole day, and a timestamp needs a time zone (``Z``).

        Result: ``{number_matched, returned, truncated, items}``.
        ``number_matched`` is the catalog's total match count, or null when the
        catalog reports none (Planetary Computer, Copernicus). ``truncated``
        is true when more items matched than ``limit`` allowed. Catalogs
        return the newest items first, so a truncated result is missing the
        oldest dates: do not count or summarize per period from a truncated
        result. Use ``number_matched`` for the total, and raise ``limit`` (at
        most 1,000; ``summary=true`` keeps that small) or search each period
        separately for per-period counts. With no count, ``truncated`` is also
        true when exactly ``limit`` items matched and the catalog offered
        another page.
        Paging: the tool requests at most 100 items per page and follows the
        catalog's next links until ``limit`` items are collected (default 100,
        at most 1,000) or the catalog has no more matches. A next link to
        another scheme, host or port, or more than ``ceil(limit / 100) + 2``
        pages, is an ``upstream`` error, never a partial result.

        Filters and order:

        * ``max_cloud_coverage`` - keep items whose ``eo:cloud_cover`` is at
          most this percentage (0-100, inclusive). Sent as the STAC Query
          extension ``{"eo:cloud_cover": {"lte": value}}``; the catalog applies
          it, and items without ``eo:cloud_cover`` don't match. CQL2 filters
          are not supported.
        * ``sortby`` - comma-separated fields, each with an optional leading
          ``-`` (descending) or ``+`` (ascending, the default):
          ``"eo:cloud_cover"`` for least cloudy first, ``"-datetime"`` for
          newest first, ``"eo:cloud_cover,-datetime"``. Property names are sent
          as ``properties.<name>``; ``id`` and ``collection`` as is.

        Result size: a full Earth Search Sentinel-2 item is about 21 KB (35
        assets), so 100 full items are about 2 MB. ``summary=true`` returns
        compact items ``{id, datetime, cloud_cover, bbox (4 decimals),
        mgrs_tile, boa_offset_applied, hrefs}``, where ``hrefs`` maps only the
        asset keys named in ``assets`` to their URLs: about 220 characters per
        item plus about 130 per asset href, so about 50 items with up to 3
        assets stay under 30,000 characters. Without ``summary``, ``assets``
        trims each full item's ``assets`` to the named keys; keys an item
        lacks are skipped. Earth Search Sentinel-2 L2A keys include ``blue``,
        ``green``, ``red``, ``nir`` (B08), ``nir08`` (B8A), ``swir16`` (B11),
        ``swir22`` (B12), ``scl`` and ``visual``.

        Errors: malformed parameters raise a ``validation`` error before any
        request. A catalog rejection is an error, never an empty result: HTTP
        400/422 -> ``validation`` with the catalog's message, 404 ->
        ``not-found``, other 4xx -> ``upstream``. Failures reaching the source
        are mapped onto the shared ``Error_Taxonomy`` (Requirement 11.2) by
        :meth:`_refine_stac_error`:

        * an unreachable / >30s source -> an **availability** error
          (``NETWORK``) identifying the source, with no partial results
          (Requirement 7.11);
        * a missing/invalid proprietary credential -> an **authentication**
          error naming the credential, with no partial data (Requirement 7.8).
        """
        try:
            return await stac_search_result(
                bbox=bbox,
                datetime_range=datetime_range,
                collections=collections,
                limit=limit,
                http=self.http,
                api_url=self.api_url,
                max_cloud_coverage=max_cloud_coverage,
                sortby=sortby,
                summary=summary,
                assets=assets,
            )
        except GeoError as exc:
            # Already taxonomy-classified (HttpClient / inner validation).
            raise self._refine_stac_error(exc) from exc
        except Exception as exc:  # pragma: no cover - defensive catch-all
            # Unmapped library/transport error -> UPSTREAM, original retained.
            mapped = self.map_error(exc, source=self.server_name)
            raise self._refine_stac_error(mapped) from exc

    async def stac_search_multi(
        self,
        *,
        bbox: Tuple[float, float, float, float],
        datetime_range: Tuple[str, str],
        collections: Optional[List[str]] = None,
        limit: int = DEFAULT_LIMIT,
        dedupe: str = "scene",
    ) -> StacSearchResult:
        """Federated STAC search across the known catalogs (graceful degradation).

        Queries Earth Search, Planetary Computer, CMR-STAC, Copernicus, and USGS
        concurrently through the shared HTTP client, paging each catalog (100
        items per request) up to ``limit`` (default 100, at most 1,000; each
        full item is about 21 KB), **round-robin merges** the
        matches (one per catalog in turn) up to ``limit``, and returns a
        :class:`~geo_stac.search.StacSearchResult` with per-source provenance:
        ``{returned, truncated, partial, sources, items}``. ``truncated`` is
        true when more matches exist than were returned, because the merge
        stopped at ``limit`` or a catalog's own search did; each source
        reports its ``count`` in the merge, its ``number_matched`` (null when
        the catalog reports none) and its own ``truncated``. Do not count per
        period from a truncated result; raise ``limit`` or narrow the search.
        ``dedupe`` controls cross-catalog de-duplication: ``"scene"`` (default)
        collapses the same physical scene published by multiple catalogs under
        different ids into one item (by acquisition instant + MGRS tile), while
        ``"id"`` keeps each catalog's copy. A malformed bbox/datetime/limit or an
        unknown ``dedupe`` raises a ``ValidationError`` before any network call
        (Requirement 7.12); an unavailable source, or one that rejects the
        request with HTTP 4xx, does not fail the search - it
        is reported in ``sources`` and the result is marked ``partial``
        (Requirement 7.11-style graceful degradation).
        """
        return await stac_search_multi(
            bbox=bbox,
            datetime_range=datetime_range,
            collections=collections,
            limit=limit,
            http=self.http,
            endpoints=dict(KNOWN_STAC_ENDPOINTS),
            dedupe=dedupe,
        )

    async def list_collections(
        self,
        *,
        catalog: Optional[str] = None,
        api_url: Optional[str] = None,
        query: Optional[str] = None,
        limit: int = 100,
    ) -> CollectionList:
        """List the collections a STAC catalog offers (discover what to request).

        Answers "what data can I request here?" — the returned ids are exactly
        what ``stac_search`` / ``stac_search_multi`` accept in ``collections``
        (required by Planetary Computer and CMR-STAC). Pass a known ``catalog``
        name (``earth-search``, ``planetary-computer``, ``cmr-stac``,
        ``copernicus``, ``usgs``) or an ``api_url``, and an optional ``query``
        substring (e.g. ``"sentinel"``) to narrow a large catalog. An unknown
        catalog, both/neither of ``catalog``/``api_url``, or a non-positive
        ``limit`` raises a ``ValidationError`` before any network call;
        source failures map onto the shared ``Error_Taxonomy``.

        ``api_url`` hosts that are or resolve to loopback, link-local, private
        or reserved addresses are refused with a ``validation`` error unless
        the operator lists them in ``GEO_ALLOW_PRIVATE_HOSTS``. A catalog's
        4xx error text is quoted only for the known catalogs; other hosts get
        the HTTP status only.
        """
        try:
            return await list_collections(
                catalog=catalog,
                api_url=api_url,
                query=query,
                limit=limit,
                http=self.http,
            )
        except GeoError as exc:
            raise self._refine_stac_error(exc) from exc
        except Exception as exc:  # pragma: no cover - defensive catch-all
            raise self._refine_stac_error(
                self.map_error(exc, source=self.server_name)
            ) from exc

    def _refine_stac_error(self, exc: GeoError) -> GeoError:
        """Refine a taxonomy-classified STAC error for Requirements 7.8 / 7.11.

        * :class:`~geo_common.errors.NetworkError` (the source is unreachable or
          exceeded the 30s budget) is re-stated as an **availability** error
          that identifies the unavailable source and records that no partial
          results were returned (Requirement 7.11).
        * :class:`~geo_common.errors.AuthenticationError` (the source rejected
          the credential, e.g. HTTP 401) is re-stated to **name** the proprietary
          credential associated with the source, with no partial data
          (Requirement 7.8).

        Every other category (``validation``, ``authorization``, ``rate-limit``,
        ``not-found``, ``upstream``) already names a correct taxonomy mapping of
        the STAC API error and is returned unchanged (Requirement 11.2).
        """
        source = exc.source or self._source_label()

        if isinstance(exc, NetworkError):
            detail = dict(exc.detail or {})
            detail.update({"source": source, "partial_results": False})
            return NetworkError(
                f"STAC source {source!r} is unavailable or did not respond "
                "within 30 seconds; no partial results were returned",
                source=source,
                detail=detail,
                original=exc.original,
            )

        if isinstance(exc, AuthenticationError):
            credential_key = self._credential_key_for_source(source)
            detail = dict(exc.detail or {})
            detail.update({"source": source, "partial_results": False})
            if credential_key:
                detail["missing_or_invalid_key"] = credential_key
                message = (
                    f"STAC source {source!r} rejected the request: the "
                    f"{credential_key!r} credential is missing or invalid; no "
                    "data was returned"
                )
            else:
                message = (
                    f"STAC source {source!r} rejected the request: a missing or "
                    "invalid credential; no data was returned"
                )
            return AuthenticationError(
                message,
                source=source,
                detail=detail,
                original=exc.original,
            )

        return exc

    def _source_label(self) -> str:
        """A secret-free identifier for the configured STAC source."""
        try:
            host = httpx_url_host(self.api_url)
        except Exception:  # pragma: no cover - defensive; malformed URL
            host = None
        return host or self.server_name

    def _credential_key_for_source(self, source: Optional[str]) -> Optional[str]:
        """Resolve the ``mcp.json`` key for a credentialed STAC source host."""
        if not source:
            return None
        return self._CREDENTIAL_KEY_BY_HOST.get(source)


def httpx_url_host(url: str) -> Optional[str]:
    """Return the host of ``url`` (secret-free), or ``None`` if unparseable."""
    import httpx

    return httpx.URL(url).host or None


def main() -> None:
    """Console entry point: serve geo-stac over MCP stdio.

    Runs the startup credential guard, then serves this server's registered
    tools over stdin/stdout via the shared geo-common MCP runtime until the
    client disconnects.
    """
    GeoStacServer().run()


if __name__ == "__main__":  # pragma: no cover - module CLI shim
    main()
