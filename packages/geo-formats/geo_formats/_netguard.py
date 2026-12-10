"""Address guard for agent-supplied URLs: refuse non-public hosts at connect time.

An MCP server that fetches URLs chosen by an agent must not become a way to
reach the host's own network: loopback services, instance metadata
(169.254.169.254, fd00:ec2::254), private ranges or reserved space. This module
provides httpx transports that enforce that rule where it matters, at the
moment a TCP connection is opened:

* The hostname is resolved once, every resolved address is checked, and the
  connection is made to the exact address that was checked. A DNS answer that
  changes between the check and the connect (DNS rebinding) therefore cannot
  slip a private address through, and one private record in a mixed answer
  rejects the whole host.
* TLS stays bound to the hostname (httpcore passes the URL host as the SNI and
  certificate name), and connections are pooled by hostname as before.
* An operator can allow specific hosts or networks with the
  ``GEO_ALLOW_PRIVATE_HOSTS`` environment variable: hostnames, IP addresses or
  CIDR ranges separated by commas or whitespace. A listed hostname is trusted
  without an address check; a listed network allows the addresses inside it.
  A malformed entry fails server startup with a ``ValidationError``.
* Only ``http`` and ``https`` URLs are fetched.
* An optional response cap bounds the raw and the decoded (gzip/deflate) size
  of each response body while it is read.

The environment proxy (``HTTP(S)_PROXY``, ``ALL_PROXY``, ``NO_PROXY``) keeps
working: httpx ignores those variables once a transport is supplied, so the
transport routes proxied requests itself. Through a proxy the target is
resolved and checked here, but the proxy resolves it again, so rebinding
protection through a proxy is only as good as the proxy. In a network where
only the proxy can resolve public names, list the data hosts in
``GEO_ALLOW_PRIVATE_HOSTS`` so they skip the local resolution.

Shared copy: keep identical in geo_raster/_netguard.py, geo_stac/_netguard.py and
geo_formats/_netguard.py; consolidate into geo-common once all three are merged.
"""

from __future__ import annotations

import ipaddress
import os
import re
import socket
import urllib.request
import zlib
from dataclasses import dataclass
from typing import (
    Any,
    AsyncIterator,
    Awaitable,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import anyio
import httpcore
import httpx

from geo_common.errors import UpstreamError, ValidationError

__all__ = [
    "ALLOW_PRIVATE_HOSTS_ENV",
    "AddressPolicy",
    "BlockedAddressError",
    "GuardedAsyncTransport",
    "GuardedSyncTransport",
    "ResponseTooLargeError",
    "address_kind",
    "positive_int_from_env",
]

#: Operator setting listing the hosts and networks that may be fetched even
#: though they are not public.
ALLOW_PRIVATE_HOSTS_ENV = "GEO_ALLOW_PRIVATE_HOSTS"

IPAddress = Union[ipaddress.IPv4Address, ipaddress.IPv6Address]
IPNetwork = Union[ipaddress.IPv4Network, ipaddress.IPv6Network]
#: ``resolver(host, port, timeout) -> [address, ...]`` for the async transport.
AsyncResolver = Callable[[str, int, Optional[float]], Awaitable[List[str]]]
#: ``resolver(host, port, timeout) -> [address, ...]`` for the sync transport.
SyncResolver = Callable[[str, int, Optional[float]], List[str]]

_NAT64_PREFIX = ipaddress.IPv6Network("64:ff9b::/96")
_HOSTNAME_RE = re.compile(
    r"^[a-z0-9_]([a-z0-9_-]*[a-z0-9_])?(\.[a-z0-9_]([a-z0-9_-]*[a-z0-9_])?)*$"
)
_TOKEN_SPLIT_RE = re.compile(r"[\s,]+")
_SIZE_CHECKED_ENCODINGS = ("", "identity", "gzip", "deflate")
_METER_STEP = 65536
_NO_HOOK = (
    "the installed httpx/httpcore has no network-backend hook; the address "
    "guard cannot be installed"
)


class BlockedAddressError(ValidationError):
    """A URL was refused because its host is not a public address.

    A :class:`~geo_common.errors.ValidationError`, so the agent sees a
    ``validation`` error it can act on; never retried by ``HttpClient``.
    """


class ResponseTooLargeError(UpstreamError):
    """A response body exceeded the transport's size cap while being read."""


# ---------------------------------------------------------------------------
# Address classification and policy
# ---------------------------------------------------------------------------


def address_kind(ip: IPAddress) -> Optional[str]:
    """Return ``None`` for a public address, else why it is not public.

    The reason is one of ``"loopback"``, ``"link-local"``, ``"unspecified"``,
    ``"multicast"``, ``"reserved"``, ``"private"`` or ``"non-public"``. An IPv6
    address that embeds an IPv4 address (IPv4-mapped, 6to4, or the NAT64
    well-known prefix ``64:ff9b::/96``) is judged by the embedded address
    first, so ``::ffff:127.0.0.1`` is loopback and ``64:ff9b::a9fe:a9fe`` is
    link-local. Multicast is never public, even where Python reports it global.
    """
    for embedded in _embedded_ipv4(ip):
        kind = _own_kind(embedded)
        if kind is not None:
            return kind
    return _own_kind(ip)


def _embedded_ipv4(ip: IPAddress) -> List[ipaddress.IPv4Address]:
    if not isinstance(ip, ipaddress.IPv6Address):
        return []
    found: List[ipaddress.IPv4Address] = []
    if ip.ipv4_mapped is not None:
        found.append(ip.ipv4_mapped)
    if ip.sixtofour is not None:
        found.append(ip.sixtofour)
    if ip in _NAT64_PREFIX:
        found.append(ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF))
    return found


def _own_kind(ip: IPAddress) -> Optional[str]:
    if ip.is_loopback:
        return "loopback"
    if ip.is_link_local:
        return "link-local"
    if ip.is_unspecified:
        return "unspecified"
    if ip.is_multicast:
        return "multicast"
    if ip.is_reserved:
        return "reserved"
    if ip.is_private:
        return "private"
    if not ip.is_global:
        return "non-public"
    return None


def _strip_host(host: str) -> str:
    """Drop IPv6 brackets and a ``%zone`` suffix from a host or address."""
    text = host.strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    return text.split("%", 1)[0]


def _parse_ip(text: str) -> Optional[IPAddress]:
    try:
        return ipaddress.ip_address(_strip_host(text))
    except ValueError:
        return None


def _is_ip_literal(host: str) -> bool:
    return _parse_ip(host) is not None


def _article(word: str) -> str:
    return "an" if word[:1] in "aeiou" else "a"


@dataclass(frozen=True)
class AddressPolicy:
    """Which non-public hosts an operator allows (empty: none).

    ``hosts`` are trusted hostnames (lower-case, no trailing dot): they are
    fetched without any address check. ``networks`` are IP ranges whose
    addresses are allowed even though they are not public.
    """

    hosts: frozenset[str] = frozenset()
    networks: Tuple[IPNetwork, ...] = ()

    @classmethod
    def from_env(
        cls, env: Optional[Mapping[str, str]] = None, *, source: str
    ) -> "AddressPolicy":
        """Parse ``GEO_ALLOW_PRIVATE_HOSTS`` from ``env`` (default ``os.environ``).

        Unset or blank allows nothing. Each entry is an IP address, a CIDR
        range or a hostname; anything else raises :class:`ValidationError`
        naming the variable and the entry.
        """
        raw = (env if env is not None else os.environ).get(ALLOW_PRIVATE_HOSTS_ENV) or ""
        hosts: List[str] = []
        networks: List[IPNetwork] = []
        for token in _TOKEN_SPLIT_RE.split(raw.strip()):
            if not token:
                continue
            try:
                networks.append(ipaddress.ip_network(token, strict=False))
                continue
            except ValueError:
                pass
            name = token.lower().rstrip(".")
            if name and _HOSTNAME_RE.match(name):
                hosts.append(name)
                continue
            raise ValidationError(
                f"{ALLOW_PRIVATE_HOSTS_ENV} entries must be hostnames, IP addresses "
                f"or CIDR ranges separated by commas or spaces; {token!r} is not one",
                source=source,
                detail={"parameter": ALLOW_PRIVATE_HOSTS_ENV},
            )
        return cls(hosts=frozenset(hosts), networks=tuple(networks))

    def allows_host(self, host: str) -> bool:
        """Whether ``host`` is a hostname the operator listed (trusted as is)."""
        return host.lower().rstrip(".") in self.hosts

    def check(self, host: str, addresses: Sequence[str], *, source: str) -> None:
        """Raise :class:`BlockedAddressError` unless every address may be fetched.

        An address may be fetched when it is public or inside one of
        :attr:`networks`. One blocked address rejects the host.
        """
        literal = _is_ip_literal(host)
        for addr in addresses:
            ip = _parse_ip(addr)
            kind = "non-public" if ip is None else address_kind(ip)
            if kind is None:
                continue
            if ip is not None and any(ip in net for net in self.networks):
                continue
            if literal:
                message = (
                    f"{source} does not fetch from {host}: it is {_article(kind)} "
                    f"{kind} address. An operator can allow it by adding it to "
                    f"{ALLOW_PRIVATE_HOSTS_ENV}."
                )
            else:
                message = (
                    f"{source} does not fetch from {host}: it resolves to "
                    f"{_article(kind)} {kind} address. An operator can allow it by "
                    f"adding the host to {ALLOW_PRIVATE_HOSTS_ENV}."
                )
            raise BlockedAddressError(
                message,
                source=source,
                detail={
                    "host": host,
                    "address": addr,
                    "kind": kind,
                    "setting": ALLOW_PRIVATE_HOSTS_ENV,
                },
            )


def positive_int_from_env(
    name: str,
    default: int,
    *,
    env: Optional[Mapping[str, str]] = None,
    source: str,
) -> int:
    """Read a positive integer setting; unset or blank means ``default``.

    Anything that is not a positive integer raises :class:`ValidationError`
    naming the variable, so a typo fails at server startup.
    """
    raw = ((env if env is not None else os.environ).get(name) or "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value <= 0:
        raise ValidationError(
            f"{name} must be a positive integer, got {raw!r}",
            source=source,
            detail={"parameter": name},
        )
    return value


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------


def _unique_addresses(infos: Iterable[Any], host: str) -> List[str]:
    seen: List[str] = []
    for info in infos:
        addr = str(info[4][0])
        if addr not in seen:
            seen.append(addr)
    if not seen:
        raise httpcore.ConnectError(f"{host} did not resolve to any address")
    return seen


async def _resolve_async(host: str, port: int, timeout: Optional[float]) -> List[str]:
    try:
        if timeout is None:
            infos = await anyio.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        else:
            with anyio.fail_after(timeout):
                infos = await anyio.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except TimeoutError as exc:
        raise httpcore.ConnectTimeout(f"timed out resolving {host}") from exc
    except OSError as exc:
        raise httpcore.ConnectError(str(exc)) from exc
    return _unique_addresses(infos, host)


def _resolve_sync(host: str, port: int, timeout: Optional[float]) -> List[str]:
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise httpcore.ConnectError(str(exc)) from exc
    return _unique_addresses(infos, host)


# ---------------------------------------------------------------------------
# Connect-time network backends
# ---------------------------------------------------------------------------


class _GuardedAsyncBackend(httpcore.AsyncNetworkBackend):
    """Wraps the pool's backend: resolve, check, then connect to that address."""

    def __init__(
        self,
        inner: httpcore.AsyncNetworkBackend,
        *,
        policy: AddressPolicy,
        source: str,
        resolver: AsyncResolver,
    ) -> None:
        self._inner = inner
        self._policy = policy
        self._source = source
        self._resolve = resolver

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: Optional[float] = None,
        local_address: Optional[str] = None,
        socket_options: Optional[Iterable[Any]] = None,
    ) -> httpcore.AsyncNetworkStream:
        if self._policy.allows_host(host):
            return await self._inner.connect_tcp(
                host,
                port,
                timeout=timeout,
                local_address=local_address,
                socket_options=socket_options,
            )
        addresses = [host] if _is_ip_literal(host) else await self._resolve(host, port, timeout)
        self._policy.check(host, addresses, source=self._source)
        last: Optional[Exception] = None
        for addr in addresses:
            try:
                return await self._inner.connect_tcp(
                    addr,
                    port,
                    timeout=timeout,
                    local_address=local_address,
                    socket_options=socket_options,
                )
            except (httpcore.ConnectError, httpcore.ConnectTimeout) as exc:
                last = exc
        if last is None:
            raise httpcore.ConnectError(f"{host} did not resolve to any address")
        raise last

    async def connect_unix_socket(
        self,
        path: str,
        timeout: Optional[float] = None,
        socket_options: Optional[Iterable[Any]] = None,
    ) -> httpcore.AsyncNetworkStream:
        raise BlockedAddressError(
            f"{self._source} does not connect to Unix sockets",
            source=self._source,
            detail={"setting": ALLOW_PRIVATE_HOSTS_ENV},
        )

    async def sleep(self, seconds: float) -> None:
        await self._inner.sleep(seconds)


class _GuardedSyncBackend(httpcore.NetworkBackend):
    """Synchronous twin of :class:`_GuardedAsyncBackend`."""

    def __init__(
        self,
        inner: httpcore.NetworkBackend,
        *,
        policy: AddressPolicy,
        source: str,
        resolver: SyncResolver,
    ) -> None:
        self._inner = inner
        self._policy = policy
        self._source = source
        self._resolve = resolver

    def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: Optional[float] = None,
        local_address: Optional[str] = None,
        socket_options: Optional[Iterable[Any]] = None,
    ) -> httpcore.NetworkStream:
        if self._policy.allows_host(host):
            return self._inner.connect_tcp(
                host,
                port,
                timeout=timeout,
                local_address=local_address,
                socket_options=socket_options,
            )
        addresses = [host] if _is_ip_literal(host) else self._resolve(host, port, timeout)
        self._policy.check(host, addresses, source=self._source)
        last: Optional[Exception] = None
        for addr in addresses:
            try:
                return self._inner.connect_tcp(
                    addr,
                    port,
                    timeout=timeout,
                    local_address=local_address,
                    socket_options=socket_options,
                )
            except (httpcore.ConnectError, httpcore.ConnectTimeout) as exc:
                last = exc
        if last is None:
            raise httpcore.ConnectError(f"{host} did not resolve to any address")
        raise last

    def connect_unix_socket(
        self,
        path: str,
        timeout: Optional[float] = None,
        socket_options: Optional[Iterable[Any]] = None,
    ) -> httpcore.NetworkStream:
        raise BlockedAddressError(
            f"{self._source} does not connect to Unix sockets",
            source=self._source,
            detail={"setting": ALLOW_PRIVATE_HOSTS_ENV},
        )

    def sleep(self, seconds: float) -> None:
        self._inner.sleep(seconds)


# ---------------------------------------------------------------------------
# Response size metering
# ---------------------------------------------------------------------------


class _ResponseMeter:
    """Counts raw and decoded body bytes; raises once either passes the limit.

    The decoded size is measured by inflating gzip/deflate bodies here and
    discarding the output (httpx decodes the body again for the caller). A
    body this meter cannot inflate stops being metered for its decoded size;
    httpx then reports the decoding error itself.
    """

    def __init__(
        self, *, encoding: str, limit: int, too_large: Callable[[], Exception]
    ) -> None:
        self._limit = limit
        self._too_large = too_large
        self._encoding = encoding
        self._raw = 0
        self._decoded = 0
        self._first = True
        self._decoder: Any = None
        if encoding == "gzip":
            self._decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
        elif encoding == "deflate":
            self._decoder = zlib.decompressobj()

    def feed(self, chunk: bytes) -> None:
        self._raw += len(chunk)
        if self._raw > self._limit:
            raise self._too_large()
        if self._decoder is None or not chunk:
            return
        first, self._first = self._first, False
        before = self._decoded
        try:
            self._inflate(chunk)
        except zlib.error:
            if not (first and self._encoding == "deflate"):
                self._decoder = None
                return
            # A raw deflate stream without the zlib wrapper (as httpx allows).
            self._decoded = before
            self._decoder = zlib.decompressobj(-zlib.MAX_WBITS)
            try:
                self._inflate(chunk)
            except zlib.error:
                self._decoder = None

    def _inflate(self, data: bytes) -> None:
        decoder = self._decoder
        while True:
            out = decoder.decompress(data, _METER_STEP)
            self._decoded += len(out)
            if self._decoded > self._limit:
                raise self._too_large()
            data = decoder.unconsumed_tail
            if not data and len(out) < _METER_STEP:
                return


class _CappedAsyncStream(httpx.AsyncByteStream):
    def __init__(self, inner: httpx.AsyncByteStream, meter: _ResponseMeter) -> None:
        self._inner = inner
        self._meter = meter

    async def __aiter__(self) -> AsyncIterator[bytes]:
        async for chunk in self._inner:
            self._meter.feed(chunk)
            yield chunk

    async def aclose(self) -> None:
        await self._inner.aclose()


class _CappedSyncStream(httpx.SyncByteStream):
    def __init__(self, inner: httpx.SyncByteStream, meter: _ResponseMeter) -> None:
        self._inner = inner
        self._meter = meter

    def __iter__(self) -> Iterator[bytes]:
        for chunk in self._inner:
            self._meter.feed(chunk)
            yield chunk

    def close(self) -> None:
        self._inner.close()


# ---------------------------------------------------------------------------
# Transports
# ---------------------------------------------------------------------------


def _environment_proxy(scheme: str, host: str) -> Optional[str]:
    """The environment proxy URL for ``scheme``/``host``, or ``None`` (direct)."""
    proxies = urllib.request.getproxies_environment()
    if not proxies:
        return None
    if urllib.request.proxy_bypass_environment(host, proxies):
        return None
    url = proxies.get(scheme) or proxies.get("all")
    if not url:
        return None
    return url if "://" in url else f"http://{url}"


def _target_port(url: httpx.URL) -> int:
    if url.port is not None:
        return url.port
    return 443 if url.scheme == "https" else 80


def _connect_timeout(request: httpx.Request) -> Optional[float]:
    timeouts = request.extensions.get("timeout") or {}
    return timeouts.get("connect")


def _content_encoding(headers: httpx.Headers) -> str:
    return (headers.get("content-encoding") or "").strip().lower()


def _content_length(headers: httpx.Headers) -> Optional[int]:
    raw = headers.get("content-length")
    if raw is None:
        return None
    try:
        return int(raw.strip())
    except ValueError:
        return None


class _GuardBase:
    """State and checks shared by the async and sync transports."""

    _source: str
    _policy: AddressPolicy
    _max_response_bytes: Optional[int]
    _limit_name: str

    def _check_scheme(self, request: httpx.Request) -> str:
        scheme = request.url.scheme.lower()
        if scheme not in ("http", "https"):
            raise BlockedAddressError(
                f"{self._source} fetches only http and https URLs",
                source=self._source,
                detail={"scheme": scheme},
            )
        return scheme

    def _prepare(self, request: httpx.Request) -> None:
        if self._max_response_bytes is not None:
            request.headers["Accept-Encoding"] = "gzip, deflate"

    def _too_large(self, host: str) -> ResponseTooLargeError:
        limit = self._max_response_bytes or 0
        return ResponseTooLargeError(
            f"response from {host} is larger than {limit:,} bytes ({self._limit_name})",
            source=self._source,
            detail={"host": host, "limit": limit, "setting": self._limit_name},
        )

    def _meter_for(self, response: httpx.Response, host: str) -> Optional[Exception]:
        """Return an error to raise before reading the body, or ``None``."""
        encoding = _content_encoding(response.headers)
        if encoding not in _SIZE_CHECKED_ENCODINGS:
            return UpstreamError(
                f"response from {host} uses content-encoding {encoding!r}, which "
                f"{self._source} cannot size-check",
                source=self._source,
                detail={"host": host, "content_encoding": encoding},
            )
        declared = _content_length(response.headers)
        if declared is not None and declared > (self._max_response_bytes or 0):
            return self._too_large(host)
        return None

    def _new_meter(self, response: httpx.Response, host: str) -> _ResponseMeter:
        return _ResponseMeter(
            encoding=_content_encoding(response.headers),
            limit=self._max_response_bytes or 0,
            too_large=lambda: self._too_large(host),
        )


class GuardedAsyncTransport(_GuardBase, httpx.AsyncBaseTransport):
    """An ``httpx`` async transport that refuses non-public hosts.

    Pass it to :class:`geo_common.http.HttpClient` (``transport=``). ``policy``
    defaults to :meth:`AddressPolicy.from_env`. ``max_response_bytes`` (with
    ``limit_name``, the setting named in the error) caps each response body.
    ``network_backend``, ``resolver`` and ``proxy_transport_factory`` exist for
    tests.
    """

    def __init__(
        self,
        policy: Optional[AddressPolicy] = None,
        *,
        source: str,
        max_response_bytes: Optional[int] = None,
        limit_name: Optional[str] = None,
        network_backend: Optional[httpcore.AsyncNetworkBackend] = None,
        resolver: Optional[AsyncResolver] = None,
        proxy_transport_factory: Optional[Callable[[str], httpx.AsyncBaseTransport]] = None,
    ) -> None:
        self._source = source
        self._policy = policy if policy is not None else AddressPolicy.from_env(source=source)
        self._max_response_bytes = max_response_bytes
        self._limit_name = limit_name or "max_response_bytes"
        self._resolver: AsyncResolver = resolver if resolver is not None else _resolve_async
        self._proxy_factory = (
            proxy_transport_factory
            if proxy_transport_factory is not None
            else (lambda url: httpx.AsyncHTTPTransport(proxy=url))
        )
        self._proxy_transports: Dict[str, httpx.AsyncBaseTransport] = {}
        self._direct = httpx.AsyncHTTPTransport()
        pool = getattr(self._direct, "_pool", None)
        if not isinstance(pool, httpcore.AsyncConnectionPool) or not hasattr(
            pool, "_network_backend"
        ):
            raise RuntimeError(_NO_HOOK)
        pool._network_backend = _GuardedAsyncBackend(
            network_backend if network_backend is not None else pool._network_backend,
            policy=self._policy,
            source=source,
            resolver=self._resolver,
        )

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        scheme = self._check_scheme(request)
        host = request.url.host
        self._prepare(request)
        proxy_url = _environment_proxy(scheme, host)
        if proxy_url is None:
            response = await self._direct.handle_async_request(request)
        else:
            if not self._policy.allows_host(host):
                await self._check_through_proxy(request, host)
            transport = self._proxy_transports.get(proxy_url)
            if transport is None:
                transport = self._proxy_factory(proxy_url)
                self._proxy_transports[proxy_url] = transport
            response = await transport.handle_async_request(request)
        if self._max_response_bytes is None:
            return response
        error = self._meter_for(response, host)
        if error is not None:
            await response.aclose()
            raise error
        return httpx.Response(
            status_code=response.status_code,
            headers=response.headers,
            stream=_CappedAsyncStream(response.stream, self._new_meter(response, host)),  # type: ignore[arg-type]
            extensions=response.extensions,
            request=request,
        )

    async def _check_through_proxy(self, request: httpx.Request, host: str) -> None:
        if _is_ip_literal(host):
            addresses = [host]
        else:
            try:
                addresses = await self._resolver(
                    host, _target_port(request.url), _connect_timeout(request)
                )
            except httpcore.ConnectTimeout as exc:
                raise httpx.ConnectTimeout(str(exc), request=request) from exc
            except httpcore.ConnectError as exc:
                raise httpx.ConnectError(str(exc), request=request) from exc
        self._policy.check(host, addresses, source=self._source)

    async def aclose(self) -> None:
        await self._direct.aclose()
        for transport in self._proxy_transports.values():
            await transport.aclose()


class GuardedSyncTransport(_GuardBase, httpx.BaseTransport):
    """Synchronous twin of :class:`GuardedAsyncTransport` (for ``httpx.Client``)."""

    def __init__(
        self,
        policy: Optional[AddressPolicy] = None,
        *,
        source: str,
        max_response_bytes: Optional[int] = None,
        limit_name: Optional[str] = None,
        network_backend: Optional[httpcore.NetworkBackend] = None,
        resolver: Optional[SyncResolver] = None,
        proxy_transport_factory: Optional[Callable[[str], httpx.BaseTransport]] = None,
    ) -> None:
        self._source = source
        self._policy = policy if policy is not None else AddressPolicy.from_env(source=source)
        self._max_response_bytes = max_response_bytes
        self._limit_name = limit_name or "max_response_bytes"
        self._resolver: SyncResolver = resolver if resolver is not None else _resolve_sync
        self._proxy_factory = (
            proxy_transport_factory
            if proxy_transport_factory is not None
            else (lambda url: httpx.HTTPTransport(proxy=url))
        )
        self._proxy_transports: Dict[str, httpx.BaseTransport] = {}
        self._direct = httpx.HTTPTransport()
        pool = getattr(self._direct, "_pool", None)
        if not isinstance(pool, httpcore.ConnectionPool) or not hasattr(
            pool, "_network_backend"
        ):
            raise RuntimeError(_NO_HOOK)
        pool._network_backend = _GuardedSyncBackend(
            network_backend if network_backend is not None else pool._network_backend,
            policy=self._policy,
            source=source,
            resolver=self._resolver,
        )

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        scheme = self._check_scheme(request)
        host = request.url.host
        self._prepare(request)
        proxy_url = _environment_proxy(scheme, host)
        if proxy_url is None:
            response = self._direct.handle_request(request)
        else:
            if not self._policy.allows_host(host):
                self._check_through_proxy(request, host)
            transport = self._proxy_transports.get(proxy_url)
            if transport is None:
                transport = self._proxy_factory(proxy_url)
                self._proxy_transports[proxy_url] = transport
            response = transport.handle_request(request)
        if self._max_response_bytes is None:
            return response
        error = self._meter_for(response, host)
        if error is not None:
            response.close()
            raise error
        return httpx.Response(
            status_code=response.status_code,
            headers=response.headers,
            stream=_CappedSyncStream(response.stream, self._new_meter(response, host)),  # type: ignore[arg-type]
            extensions=response.extensions,
            request=request,
        )

    def _check_through_proxy(self, request: httpx.Request, host: str) -> None:
        if _is_ip_literal(host):
            addresses = [host]
        else:
            try:
                addresses = self._resolver(
                    host, _target_port(request.url), _connect_timeout(request)
                )
            except httpcore.ConnectTimeout as exc:
                raise httpx.ConnectTimeout(str(exc), request=request) from exc
            except httpcore.ConnectError as exc:
                raise httpx.ConnectError(str(exc), request=request) from exc
        self._policy.check(host, addresses, source=self._source)

    def close(self) -> None:
        self._direct.close()
        for transport in self._proxy_transports.values():
            transport.close()
