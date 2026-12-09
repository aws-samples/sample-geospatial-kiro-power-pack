"""The ``geo-raster`` MCP server (Pillar B, expansion).

Wires the zonal-statistics engine (:mod:`geo_raster.zonal`) and the windowed COG
read/band-math engine (:mod:`geo_raster.window_reader`) into the shared
:class:`~geo_common.server.BaseGeoServer` contract and exposes
``zonal_statistics``, ``read_window``, ``band_math`` and ``zonal_band_math``
as MCP tools
(Requirements 7.2, 7.12, 8.7, 8.8, 12.1, 12.6). It registers the server's
Resource Catalog entries and the optional AWS credential specs, and maps any
failure reaching a wrapped source onto the shared ``Error_Taxonomy``
(Requirement 11.2).

``geo-raster`` reads raster assets directly from S3/HTTP using byte ranges, so
the two AWS keys it declares are *Optional*: public open-data raster buckets
work without them, while private buckets can supply them
(bundle-manifest.json). Optional credentials never block startup (Req 16.5).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Union

from geo_common.errors import GeoError
from geo_common.http import HttpClient
from geo_common.models import (
    CatalogEntry,
    CredentialClassification,
    CredentialSpec,
    OpennessTier,
)
from geo_common.server import BaseGeoServer

from geo_raster._netguard import AddressPolicy, GuardedAsyncTransport
from geo_raster.cog import ByteRangeReader
from geo_raster.models import FeatureCollection, ZoneStat
from geo_raster.reader import DEFAULT_S3_REGION
from geo_raster.window_models import GeoWindow, PixelWindow, RasterArray
from geo_raster.window_reader import (
    _resolve_budget,
    _resolve_zonal_budget,
    band_math as _band_math,
    read_window as _read_window,
)
from geo_raster.zonal import zonal_statistics as _zonal_statistics
from geo_raster.zonal_band_math import zonal_band_math as _zonal_band_math

__all__ = ["GeoRasterServer", "INSTALL_COMMAND", "main"]

#: The ``uvx`` command that installs this server (Requirements 2.6, 16.1).
INSTALL_COMMAND = "uvx --from ./packages/geo-raster geo-raster"


class GeoRasterServer(BaseGeoServer):
    """Pillar B (expansion) server for raster windowed reads + analytics.

    Exposes ``zonal_statistics`` (per-zone min/max/mean/sum/count/std with a no-data
    indication for zones with no overlapping cells, Requirements 8.7/8.8),
    ``read_window`` (return only the pixels inside a requested COG window via S3
    byte ranges, Requirements 7.2/12.1), ``band_math`` (NDVI/NDWI/NBR-style
    expressions over a window of one multi-band COG or of separate single-band
    COGs), and ``zonal_band_math`` (a per-pixel band-math index across separate
    single-band COGs reduced to per-zone statistics). ``read_window`` and
    ``band_math`` responses are bounded by a value budget
    (``max_window_values``, from ``GEO_RASTER_MAX_WINDOW_VALUES`` by default),
    and the zonal tools' union window by ``max_zonal_values`` (from
    ``GEO_RASTER_MAX_ZONAL_VALUES``). All outbound reads share the inherited
    :class:`HttpClient`, so they inherit retry/backoff and the 30-second
    per-request timeout; an S3 read failure after those retries aborts with
    local storage unchanged (Requirement 12.6).

    Asset hrefs come from the agent, so the default client refuses hosts that
    are or resolve to loopback, link-local (including instance metadata),
    private or reserved addresses, checked against the address actually
    connected to. An operator who serves rasters internally lists those hosts
    or networks in ``GEO_ALLOW_PRIVATE_HOSTS``; a malformed entry fails startup.
    An injected ``http`` client is used as given.
    """

    pillar = "B"
    server_name = "geo-raster"
    version = "0.4.0"

    #: Both AWS keys are Optional: public raster buckets work without them
    #: (bundle-manifest.json ``geo-raster`` credential block).
    _CREDENTIAL_SPECS = (
        CredentialSpec(
            source="AWS S3 (raster assets)",
            mcp_json_key="AWS_ACCESS_KEY_ID",
            classification=CredentialClassification.OPTIONAL,
        ),
        CredentialSpec(
            source="AWS S3 (raster assets)",
            mcp_json_key="AWS_SECRET_ACCESS_KEY",
            classification=CredentialClassification.OPTIONAL,
        ),
    )

    def __init__(
        self,
        *,
        http: Optional[HttpClient] = None,
        region: str = DEFAULT_S3_REGION,
        max_window_values: Optional[int] = None,
        max_zonal_values: Optional[int] = None,
    ) -> None:
        # Resolved first, so a malformed GEO_RASTER_MAX_WINDOW_VALUES,
        # GEO_RASTER_MAX_ZONAL_VALUES or GEO_ALLOW_PRIVATE_HOSTS fails the
        # server at startup with a ValidationError naming the variable.
        self.max_window_values = _resolve_budget(max_window_values)
        self.max_zonal_values = _resolve_zonal_budget(max_zonal_values)
        if http is None:
            http = HttpClient(
                transport=GuardedAsyncTransport(
                    AddressPolicy.from_env(source=self.server_name),
                    source=self.server_name,
                )
            )
        super().__init__(http=http)
        self.region = region
        self.register_tool("zonal_statistics", self.zonal_statistics)
        self.register_tool("read_window", self.read_window)
        self.register_tool("band_math", self.band_math)
        self.register_tool("zonal_band_math", self.zonal_band_math)

    # ------------------------------------------------------------------
    # Catalog + credential declaration (Requirements 2.1, 11.3, 16.1)
    # ------------------------------------------------------------------

    def catalog_entries(self) -> List[CatalogEntry]:
        """Register ``geo-raster``'s capabilities in the Resource Catalog."""
        return [
            CatalogEntry(
                name="zonal_statistics",
                pillar=self.pillar,
                capability_description=(
                    "Compute per-zone raster statistics (minimum, maximum, mean, "
                    "sum, count, population standard deviation) over a set of "
                    "vector zones, reading only the overlapping window directly "
                    "from S3 byte ranges; zones with no overlapping cells get a "
                    "no-data indication."
                ),
                openness_tier=OpennessTier.OPEN,
                provider_server=self.server_name,
                install_command=INSTALL_COMMAND,
            ),
            CatalogEntry(
                name="read_window",
                pillar=self.pillar,
                capability_description=(
                    "Read only the pixels inside a requested window of a "
                    "Cloud-Optimized GeoTIFF directly from S3/HTTP byte ranges, "
                    "without transferring out-of-window data or copying the full "
                    "asset (Sentinel/Landsat/HLS/MODIS/NAIP)."
                ),
                openness_tier=OpennessTier.OPEN,
                provider_server=self.server_name,
                install_command=INSTALL_COMMAND,
            ),
            CatalogEntry(
                name="band_math",
                pillar=self.pillar,
                capability_description=(
                    "Evaluate NDVI/NDWI/NBR-style band-math expressions per pixel "
                    "over a window of one multi-band Cloud-Optimized GeoTIFF "
                    "(asset_href, B<n> = band n) or of separate single-band COGs "
                    "bound to tokens (assets, e.g. Sentinel-2 B08 + B04 or B11 + "
                    "B8A), fetching only the overlapping tiles. Window boxes may "
                    "name their crs; the response is capped by a value budget."
                ),
                openness_tier=OpennessTier.OPEN,
                provider_server=self.server_name,
                install_command=INSTALL_COMMAND,
            ),
            CatalogEntry(
                name="zonal_band_math",
                pillar=self.pillar,
                capability_description=(
                    "Compute a true per-pixel band-math index (NDVI/NDWI/NBR) "
                    "across multiple single-band COGs bound to B<n> tokens, then "
                    "reduce it to per-zone statistics (min/max/mean/sum/count/"
                    "population standard deviation) over vector zones in one "
                    "call; zones may name their crs (e.g. EPSG:4326). Bridges "
                    "indices whose bands live in separate assets (e.g. "
                    "Sentinel-2 B08 + B04)."
                ),
                openness_tier=OpennessTier.OPEN,
                provider_server=self.server_name,
                install_command=INSTALL_COMMAND,
            ),
        ]

    def required_credentials(self) -> List[CredentialSpec]:
        """Declare the Optional AWS keys ``geo-raster`` can use (Req 16.1)."""
        return list(self._CREDENTIAL_SPECS)

    # ------------------------------------------------------------------
    # Tool entry point (Requirements 8.7, 8.8, 12.6, 11.2)
    # ------------------------------------------------------------------

    async def zonal_statistics(
        self,
        *,
        raster_href: str,
        zones: FeatureCollection,
        stats: Optional[Sequence[str]] = None,
        band: int = 1,
        reader: Optional[ByteRangeReader] = None,
        crs: Optional[str] = None,
    ) -> List[ZoneStat]:
        """Return per-zone statistics (Requirements 8.7, 8.8).

        ``zones`` is inline GeoJSON in the raster's CRS (UTM metres for
        Sentinel-2) unless ``crs`` names the zones' CRS, e.g. ``"EPSG:4326"``
        for lon/lat GeoJSON; the zones are then transformed to the raster's CRS.
        ``crs`` must be an authority code: ``EPSG:<number>``,
        ``ESRI:<number>`` or an OGC code such as ``OGC:CRS84``; PROJ strings,
        WKT and PROJJSON are rejected. There is no default CRS. When every zone
        is ``no_data`` because lon/lat zones were passed to a projected raster
        without ``crs``, each result carries a ``hint`` naming the raster's CRS
        and the fix.

        The union window of the zones may hold at most 16,777,216 pixels by
        default, set by the ``GEO_RASTER_MAX_ZONAL_VALUES`` environment
        variable; a larger window is rejected before any pixel is read. Split
        far-apart zones into separate, spatially compact calls.

        A very high-vertex perimeter can make this call slow or fail on the
        request payload alone — independent of the (often small) raster window.
        Reduce the geometry first with ``geo-ops.simplify`` (shape-preserving)
        → ``convex_hull`` → bbox.

        ``raster_href`` is refused when its host is or resolves to a loopback,
        link-local, private or reserved address, unless the operator lists the
        host in ``GEO_ALLOW_PRIVATE_HOSTS``.

        Validation errors for malformed stats/zones (Requirement 8.10
        validation surface) propagate unchanged, as does the ``network`` error
        indicating an S3 read failure after retries (Requirement 12.6); any
        other failure reaching the wrapped source is mapped onto the shared
        ``Error_Taxonomy`` (Requirement 11.2).
        """
        try:
            return await _zonal_statistics(
                raster_href=raster_href,
                zones=zones,
                stats=stats,
                band=band,
                http=self.http,
                region=self.region,
                reader=reader,
                crs=crs,
                max_values=self.max_zonal_values,
            )
        except GeoError:
            raise
        except Exception as exc:  # pragma: no cover - defensive catch-all
            raise self.map_error(exc, source=self.server_name) from exc

    async def read_window(
        self,
        *,
        asset_href: str,
        window: Union[PixelWindow, GeoWindow],
        bands: Optional[Sequence[int]] = None,
    ) -> RasterArray:
        """Return only the pixels inside ``window`` of one COG (Reqs 7.2, 12.1).

        ``window`` is a pixel window ``{"col_off", "row_off", "width",
        "height"}`` or a geo window ``{"bbox": [min_x, min_y, max_x, max_y]}``.
        A geo window's ``bbox`` is in the file's CRS (UTM metres for
        Sentinel-2) unless the window also gives ``crs``, e.g.
        ``{"bbox": [-104.95, 39.7, -104.949, 39.701], "crs": "EPSG:4326"}``;
        the box is then transformed to the file's CRS. ``crs`` must be an
        authority code: ``EPSG:<number>``, ``ESRI:<number>`` or an OGC code
        such as ``OGC:CRS84``; PROJ strings, WKT and PROJJSON are rejected.
        There is no default CRS: a lon/lat box without ``crs`` on a projected
        file is rejected with an error naming the file's CRS.

        The response is bounded: width x height x bands returned (every band
        when ``bands`` is omitted) may be at most 262,144 values by default, set
        by the ``GEO_RASTER_MAX_WINDOW_VALUES`` environment variable. A larger
        window is rejected before any pixel is read. For statistics over an
        area, use ``zonal_statistics`` or ``zonal_band_math`` instead.

        ``asset_href`` is refused when its host is or resolves to a loopback,
        link-local, private or reserved address, unless the operator lists the
        host in ``GEO_ALLOW_PRIVATE_HOSTS``.

        Validation errors for a malformed href/window/band list (Requirement
        7.12) propagate unchanged; any other failure reaching the wrapped source
        is mapped onto the shared ``Error_Taxonomy`` (Requirement 11.2).
        """
        try:
            return await _read_window(
                asset_href=asset_href,
                window=window,
                bands=bands,
                http=self.http,
                region=self.region,
                max_values=self.max_window_values,
            )
        except GeoError:
            raise
        except Exception as exc:  # pragma: no cover - defensive catch-all
            raise self.map_error(exc, source=self.server_name) from exc

    async def band_math(
        self,
        *,
        expression: str,
        window: Union[PixelWindow, GeoWindow],
        asset_href: Optional[str] = None,
        assets: Optional[Dict[str, str]] = None,
    ) -> RasterArray:
        """Evaluate a band-math ``expression`` per pixel over a window.

        Bind the bands with exactly one of:

        * ``asset_href``: one multi-band file. ``B<n>`` is band n of that file
          (``B1`` is its first band).
        * ``assets``: one single-band file per token, e.g.
          ``{"B08": ".../B08.tif", "B04": ".../B04.tif"}`` for Sentinel-2 on
          Earth Search, where every band is its own file. A token is ``B<n>``
          or ``B<n><letter>`` (e.g. ``B8A``) and reads the first band of its
          file. The files must share one pixel grid over the window; there is
          no resampling. For Sentinel-2 SWIR indices pair the 20 m bands (B8A
          with B11 or B12), not the 10 m B08.

        NDVI is ``(B08 - B04) / (B08 + B04)``. The result is one float64 band;
        masked pixels (nodata inputs, a zero denominator) are NaN, or the
        file's nodata value with ``asset_href``.

        ``window`` follows ``read_window``: a pixel window, or a geo window
        whose ``bbox`` is in the file's CRS unless the window gives ``crs``
        (an authority code such as ``EPSG:4326``, ``ESRI:<number>`` or
        ``OGC:CRS84``; then it is transformed; there is no default CRS, and a
        lon/lat box without ``crs`` on a projected file is rejected with the
        fix).

        The output is bounded: width x height may be at most 262,144 values by
        default, set by the ``GEO_RASTER_MAX_WINDOW_VALUES`` environment
        variable; a larger window is rejected before any pixel is read. For
        statistics over an area, use ``zonal_band_math`` (or
        ``zonal_statistics``) instead.

        Hrefs whose host is or resolves to a loopback, link-local, private or
        reserved address are refused, unless the operator lists the host in
        ``GEO_ALLOW_PRIVATE_HOSTS``.

        Validation errors (Requirement 7.12) propagate unchanged; any other
        failure is mapped onto the shared ``Error_Taxonomy`` (Requirement 11.2).
        """
        try:
            return await _band_math(
                asset_href=asset_href,
                assets=assets,
                expression=expression,
                window=window,
                http=self.http,
                region=self.region,
                max_values=self.max_window_values,
            )
        except GeoError:
            raise
        except Exception as exc:  # pragma: no cover - defensive catch-all
            raise self.map_error(exc, source=self.server_name) from exc

    async def zonal_band_math(
        self,
        *,
        assets: dict,
        expression: str,
        zones: FeatureCollection,
        stats: Optional[Sequence[str]] = None,
        crs: Optional[str] = None,
    ) -> List[ZoneStat]:
        """Per-pixel multi-asset band-math index reduced to zonal statistics.

        Binds each token in ``expression`` to its own single-band COG in
        ``assets`` (e.g. ``{"B08": ".../B08.tif", "B04": ".../B04.tif"}``; a
        token is ``B<n>`` or ``B<n><letter>`` such as ``B8A``), computes the
        index per pixel over the union window of ``zones``, and returns per-zone
        ``min``/``max``/``mean``/``sum``/``count`` — a true per-pixel
        distribution, not a ratio of means. The files must share one pixel
        grid; there is no resampling, so for Sentinel-2 SWIR indices pair the
        20 m bands (B8A with B11 or B12), not the 10 m B08.

        Zones are in the assets' CRS unless ``crs`` names theirs (e.g.
        ``"EPSG:4326"``; an authority code ``EPSG:<number>``,
        ``ESRI:<number>`` or ``OGC:CRS84``, never a PROJ string, WKT or
        PROJJSON); they are then transformed. There is no default CRS.
        When every zone is ``no_data`` because lon/lat zones were passed to
        projected assets without ``crs``, each result carries a ``hint``. As
        with ``zonal_statistics``, ``zones`` is inline GeoJSON: reduce a
        high-vertex perimeter with ``geo-ops.simplify`` → ``convex_hull`` →
        bbox before calling so the payload stays small.

        The union window of the zones may hold at most 16,777,216 pixels by
        default, set by the ``GEO_RASTER_MAX_ZONAL_VALUES`` environment
        variable; a larger window is rejected before any pixel is read. Hrefs
        whose host is or resolves to a loopback, link-local, private or
        reserved address are refused, unless the operator lists the host in
        ``GEO_ALLOW_PRIVATE_HOSTS``.

        Validation errors (Requirement 7.12) propagate
        unchanged; any other failure is mapped onto the shared ``Error_Taxonomy``
        (Requirement 11.2).
        """
        try:
            return await _zonal_band_math(
                assets=assets,
                expression=expression,
                zones=zones,
                stats=stats,
                http=self.http,
                region=self.region,
                crs=crs,
                max_values=self.max_zonal_values,
            )
        except GeoError:
            raise
        except Exception as exc:  # pragma: no cover - defensive catch-all
            raise self.map_error(exc, source=self.server_name) from exc


def main() -> None:
    """Console entry point: serve geo-raster over MCP stdio.

    Runs the startup credential guard, then serves this server's registered
    tools over stdin/stdout via the shared geo-common MCP runtime until the
    client disconnects.
    """
    GeoRasterServer().run()


if __name__ == "__main__":  # pragma: no cover - module CLI shim
    main()
