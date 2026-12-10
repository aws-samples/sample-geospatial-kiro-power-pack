"""Offline tests for the shared address guard (``_netguard``).

No test opens a real socket to a non-loopback address. Blocked cases run
against a recording ``httpcore`` mock backend, so a broken guard could only
ever reach the mock; hostnames resolve through fake resolvers.
"""

from __future__ import annotations

import gzip
import ipaddress
import socket
from typing import Any, Dict, List, Optional, Tuple

import anyio
import httpcore
import httpx
import pytest

from geo_common.errors import NetworkError, UpstreamError, ValidationError
from geo_common.http import HttpClient
from geo_common.retry import RetryPolicy

from geo_formats import _netguard
from geo_formats._netguard import (
    ALLOW_PRIVATE_HOSTS_ENV,
    AddressPolicy,
    BlockedAddressError,
    GuardedAsyncTransport,
    GuardedSyncTransport,
    ResponseTooLargeError,
    address_kind,
    positive_int_from_env,
)

SOURCE = "geo-formats"

_PROXY_VARS = (
    "http_proxy",
    "HTTP_PROXY",
    "https_proxy",
    "HTTPS_PROXY",
    "all_proxy",
    "ALL_PROXY",
    "no_proxy",
    "NO_PROXY",
)


@pytest.fixture(autouse=True)
def _no_env_proxy(monkeypatch) -> None:
    """Tests start without proxy settings and without an allow list."""
    for name in _PROXY_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv(ALLOW_PRIVATE_HOSTS_ENV, raising=False)


def _response(
    body: bytes = b"ok",
    *,
    headers: Optional[Dict[str, str]] = None,
    content_length: bool = True,
) -> bytes:
    lines = ["HTTP/1.1 200 OK", "Connection: close"]
    if content_length:
        lines.append(f"Content-Length: {len(body)}")
    for name, value in (headers or {}).items():
        lines.append(f"{name}: {value}")
    return ("\r\n".join(lines) + "\r\n\r\n").encode("ascii") + body


class _RecordingAsyncStream(httpcore.AsyncMockStream):
    def __init__(self, buffer: List[bytes], written: List[bytes]) -> None:
        super().__init__(buffer)
        self._written = written

    async def write(self, buffer: bytes, timeout: Optional[float] = None) -> None:
        self._written.append(buffer)


class _RecordingAsyncBackend(httpcore.AsyncMockBackend):
    """Serves a fresh copy of ``buffer`` per connection; records every connect."""

    def __init__(self, buffer: List[bytes]) -> None:
        super().__init__(buffer)
        self.connects: List[Tuple[str, int]] = []
        self.written: List[bytes] = []

    async def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        self.connects.append((host, port))
        return _RecordingAsyncStream(list(self._buffer), self.written)

    @property
    def sent(self) -> bytes:
        return b"".join(self.written)


class _RecordingSyncStream(httpcore.MockStream):
    def __init__(self, buffer: List[bytes], written: List[bytes]) -> None:
        super().__init__(buffer)
        self._written = written

    def write(self, buffer: bytes, timeout: Optional[float] = None) -> None:
        self._written.append(buffer)


class _RecordingSyncBackend(httpcore.MockBackend):
    def __init__(self, buffer: List[bytes]) -> None:
        super().__init__(buffer)
        self.connects: List[Tuple[str, int]] = []
        self.written: List[bytes] = []

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        self.connects.append((host, port))
        return _RecordingSyncStream(list(self._buffer), self.written)


class _FakeResolver:
    """Async resolver returning canned answers (one list per call, last repeats)."""

    def __init__(self, answers: Dict[str, List[List[str]]]) -> None:
        self._answers = answers
        self.calls: List[str] = []

    async def __call__(self, host: str, port: int, timeout: Optional[float]) -> List[str]:
        self.calls.append(host)
        answers = self._answers[host]
        return answers[min(len(self.calls_for(host)) - 1, len(answers) - 1)]

    def calls_for(self, host: str) -> List[str]:
        return [h for h in self.calls if h == host]


class _CountingTransport(httpx.AsyncBaseTransport):
    def __init__(self, inner: httpx.AsyncBaseTransport) -> None:
        self.inner = inner
        self.calls = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        return await self.inner.handle_async_request(request)

    async def aclose(self) -> None:
        await self.inner.aclose()


def _policy(value: str = "") -> AddressPolicy:
    return AddressPolicy.from_env({ALLOW_PRIVATE_HOSTS_ENV: value}, source=SOURCE)


def _client(transport: httpx.AsyncBaseTransport, sleeps: Optional[List[float]] = None) -> HttpClient:
    async def sleep(seconds: float) -> None:
        if sleeps is not None:
            sleeps.append(seconds)

    return HttpClient(RetryPolicy(max_attempts=3), transport=transport, sleep=sleep)


def _transport(
    backend: Any,
    *,
    policy: Optional[AddressPolicy] = None,
    resolver: Any = None,
    **kwargs: Any,
) -> GuardedAsyncTransport:
    return GuardedAsyncTransport(
        policy if policy is not None else _policy(),
        source=SOURCE,
        network_backend=backend,
        resolver=resolver,
        **kwargs,
    )


# 1. address_kind ------------------------------------------------------------


@pytest.mark.parametrize(
    ("address", "kind"),
    [
        ("127.0.0.1", "loopback"),
        ("::1", "loopback"),
        ("169.254.169.254", "link-local"),
        ("fe80::1", "link-local"),
        ("10.0.0.5", "private"),
        ("172.16.0.1", "private"),
        ("192.168.1.1", "private"),
        ("fd00:ec2::254", "private"),
        ("100.64.0.1", "non-public"),
        ("0.0.0.0", "unspecified"),
        ("::", "unspecified"),
        ("224.0.0.1", "multicast"),
        ("::ffff:127.0.0.1", "loopback"),
        ("64:ff9b::a9fe:a9fe", "link-local"),
        ("2002:a9fe:a9fe::1", "link-local"),
        ("240.0.0.1", "reserved"),
        ("8.8.8.8", None),
        ("2606:4700::1111", None),
        ("93.184.216.34", None),
    ],
)
def test_address_kind_table(address: str, kind: Optional[str]) -> None:
    assert address_kind(ipaddress.ip_address(address)) == kind


# 2. AddressPolicy.from_env --------------------------------------------------


def test_policy_from_env_blank_is_empty() -> None:
    assert AddressPolicy.from_env({}, source=SOURCE) == AddressPolicy()
    assert _policy("  ") == AddressPolicy()


def test_policy_from_env_parses_hosts_and_networks() -> None:
    policy = _policy("localhost, 10.0.0.0/8 127.0.0.1")
    assert policy.hosts == frozenset({"localhost"})
    assert policy.networks == (
        ipaddress.ip_network("10.0.0.0/8"),
        ipaddress.ip_network("127.0.0.1/32"),
    )
    assert _policy("Intranet.Example.").hosts == frozenset({"intranet.example"})


@pytest.mark.parametrize("token", ["*", "http://x", "10.0.0.0/33"])
def test_policy_from_env_rejects_malformed(token: str) -> None:
    with pytest.raises(ValidationError) as exc:
        _policy(f"localhost, {token}")
    assert ALLOW_PRIVATE_HOSTS_ENV in str(exc.value)
    assert repr(token) in str(exc.value)
    assert exc.value.detail == {"parameter": ALLOW_PRIVATE_HOSTS_ENV}


# 3. IP literals are refused without a connect and without a retry -----------


@pytest.mark.parametrize(
    ("url", "kind"),
    [
        ("http://127.0.0.1:9/x", "loopback"),
        ("http://[::1]:9/x", "loopback"),
        ("http://169.254.169.254/latest/meta-data/", "link-local"),
    ],
)
async def test_ip_literal_blocked_before_connect(url: str, kind: str) -> None:
    backend = _RecordingAsyncBackend([_response()])
    counting = _CountingTransport(_transport(backend))
    sleeps: List[float] = []
    client = _client(counting, sleeps)
    with pytest.raises(BlockedAddressError) as exc:
        await client.get(url)
    await client.aclose()
    assert exc.value.category.value == "validation"
    assert exc.value.detail["kind"] == kind
    assert f"it is a {kind} address" in str(exc.value)
    assert ALLOW_PRIVATE_HOSTS_ENV in str(exc.value)
    assert backend.connects == []
    assert counting.calls == 1 and sleeps == []


# 4. Hostnames resolving to private addresses --------------------------------


@pytest.mark.parametrize(
    "answer",
    [["10.0.0.5"], ["93.184.216.34", "10.0.0.5"]],
)
async def test_hostname_resolving_private_is_blocked(answer: List[str]) -> None:
    backend = _RecordingAsyncBackend([_response()])
    resolver = _FakeResolver({"internal.example": [answer]})
    client = _client(_transport(backend, resolver=resolver))
    with pytest.raises(BlockedAddressError) as exc:
        await client.get("https://internal.example/data.tif")
    await client.aclose()
    message = str(exc.value)
    assert "internal.example" in message and "resolves to a private address" in message
    assert "10.0.0.5" not in message  # the resolved IP goes in detail only
    assert exc.value.detail["address"] == "10.0.0.5"
    assert backend.connects == []


async def test_dns_failure_stays_a_network_error(monkeypatch) -> None:
    """The default resolver maps a resolution failure to a retryable network error."""

    async def no_such_host(*args: Any, **kwargs: Any) -> Any:
        raise socket.gaierror(socket.EAI_NONAME, "nodename nor servname provided")

    monkeypatch.setattr(anyio, "getaddrinfo", no_such_host)
    backend = _RecordingAsyncBackend([_response()])
    client = HttpClient(RetryPolicy(max_attempts=1), transport=_transport(backend))
    with pytest.raises(NetworkError):
        await client.get("https://missing.example/x")
    await client.aclose()
    assert backend.connects == []


async def test_default_resolver_dedupes_and_checks_every_answer(monkeypatch) -> None:
    async def answers(host: str, port: int, **kwargs: Any) -> Any:
        stream = socket.SOCK_STREAM
        return [
            (socket.AF_INET, stream, 6, "", ("93.184.216.34", port)),
            (socket.AF_INET, stream, 6, "", ("93.184.216.34", port)),
            (socket.AF_INET6, stream, 6, "", ("2606:4700::1111", port, 0, 0)),
        ]

    monkeypatch.setattr(anyio, "getaddrinfo", answers)
    assert await _netguard._resolve_async("data.example.com", 443, 5.0) == [
        "93.184.216.34",
        "2606:4700::1111",
    ]


# 5. DNS rebinding ------------------------------------------------------------


async def test_rebinding_between_requests_is_blocked() -> None:
    backend = _RecordingAsyncBackend([_response(b"first")])
    resolver = _FakeResolver({"rebind.example": [["93.184.216.34"], ["127.0.0.1"]]})
    client = _client(_transport(backend, resolver=resolver))
    first = await client.get("http://rebind.example/a")
    assert first.content == b"first"
    with pytest.raises(BlockedAddressError) as exc:
        await client.get("http://rebind.example/b")
    await client.aclose()
    assert exc.value.detail["kind"] == "loopback"
    assert backend.connects == [("93.184.216.34", 80)]
    assert len(resolver.calls) == 2


# 6. Public hosts connect to the checked address, Host header unchanged -------


async def test_public_host_connects_to_checked_address() -> None:
    backend = _RecordingAsyncBackend([_response(b"tile")])
    resolver = _FakeResolver({"data.example.com": [["93.184.216.34"]]})
    client = _client(_transport(backend, resolver=resolver))
    response = await client.get("https://data.example.com/scene/B04.tif")
    await client.aclose()
    assert response.content == b"tile"
    assert backend.connects == [("93.184.216.34", 443)]
    assert b"host: data.example.com" in backend.sent.lower()


# 7. Operator allow list -------------------------------------------------------


async def test_allowed_hostname_skips_resolution() -> None:
    backend = _RecordingAsyncBackend([_response(b"internal")])
    resolver = _FakeResolver({})
    policy = _policy("intranet.example")
    client = _client(_transport(backend, policy=policy, resolver=resolver))
    response = await client.get("http://intranet.example:8080/x.tif")
    await client.aclose()
    assert response.content == b"internal"
    assert backend.connects == [("intranet.example", 8080)]
    assert resolver.calls == []


async def test_allowed_network_admits_its_addresses() -> None:
    backend = _RecordingAsyncBackend([_response(b"lan")])
    resolver = _FakeResolver({"files.internal": [["10.0.0.5"]]})
    client = _client(_transport(backend, policy=_policy("10.0.0.0/8"), resolver=resolver))
    assert (await client.get("http://files.internal/x")).content == b"lan"
    assert (await client.get("http://10.0.0.5/y")).content == b"lan"
    with pytest.raises(BlockedAddressError):
        await client.get("http://192.168.1.1/z")
    await client.aclose()
    assert backend.connects == [("10.0.0.5", 80), ("10.0.0.5", 80)]


# 8. Response cap --------------------------------------------------------------


async def _capped_get(buffer: bytes, *, limit: int = 1024) -> Tuple[_RecordingAsyncBackend, Any]:
    backend = _RecordingAsyncBackend([buffer])
    resolver = _FakeResolver({"data.example.com": [["93.184.216.34"]]})
    transport = _transport(
        backend,
        resolver=resolver,
        max_response_bytes=limit,
        limit_name="GEO_TEST_MAX_BYTES",
    )
    client = _client(transport)
    try:
        return backend, await client.get("https://data.example.com/x")
    except Exception as exc:  # returned for the caller to assert on
        return backend, exc
    finally:
        await client.aclose()


async def test_cap_rejects_streamed_body_over_limit() -> None:
    backend, result = await _capped_get(_response(b"x" * 2048, content_length=False))
    assert isinstance(result, ResponseTooLargeError)
    assert "larger than 1,024 bytes (GEO_TEST_MAX_BYTES)" in str(result)
    assert result.detail == {"host": "data.example.com", "limit": 1024, "setting": "GEO_TEST_MAX_BYTES"}


async def test_cap_rejects_declared_length_before_reading() -> None:
    # Headers only: reading a 5000-byte body from this buffer would fail.
    head = b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: 5000\r\n\r\n"
    _backend, result = await _capped_get(head)
    assert isinstance(result, ResponseTooLargeError)


async def test_cap_counts_decoded_gzip_size() -> None:
    body = gzip.compress(b"\x00" * (1024 * 1024))
    assert len(body) < 65_536
    _backend, result = await _capped_get(
        _response(body, headers={"Content-Encoding": "gzip"}), limit=65_536
    )
    assert isinstance(result, ResponseTooLargeError)


async def test_cap_passes_small_body_and_sends_accept_encoding() -> None:
    backend, result = await _capped_get(_response(b"y" * 512))
    assert isinstance(result, httpx.Response)
    assert result.content == b"y" * 512
    assert b"accept-encoding: gzip, deflate\r\n" in backend.sent.lower()


async def test_cap_passes_small_gzip_body_decoded() -> None:
    _backend, result = await _capped_get(
        _response(gzip.compress(b"z" * 600), headers={"Content-Encoding": "gzip"})
    )
    assert isinstance(result, httpx.Response)
    assert result.content == b"z" * 600


async def test_cap_rejects_unmeasurable_encoding() -> None:
    _backend, result = await _capped_get(_response(b"abc", headers={"Content-Encoding": "br"}))
    assert isinstance(result, UpstreamError)
    assert not isinstance(result, ResponseTooLargeError)
    assert "content-encoding 'br'" in str(result)


# 9. Environment proxy ---------------------------------------------------------


def _proxied(monkeypatch, *, no_proxy: Optional[str] = None):
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:3128")
    if no_proxy is not None:
        monkeypatch.setenv("NO_PROXY", no_proxy)
    seen: List[str] = []
    factory_calls: List[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(200, content=b"via-proxy")

    def factory(proxy_url: str) -> httpx.AsyncBaseTransport:
        factory_calls.append(proxy_url)
        return httpx.MockTransport(handler)

    backend = _RecordingAsyncBackend([_response(b"direct")])
    resolver = _FakeResolver(
        {"internal.example": [["10.0.0.5"]], "data.example.com": [["93.184.216.34"]]}
    )
    transport = _transport(backend, resolver=resolver, proxy_transport_factory=factory)
    return transport, backend, factory_calls, seen


async def test_proxy_private_target_blocked_before_proxy(monkeypatch) -> None:
    transport, backend, factory_calls, _seen = _proxied(monkeypatch)
    client = _client(transport)
    with pytest.raises(BlockedAddressError):
        await client.get("https://internal.example/x")
    await client.aclose()
    assert factory_calls == [] and backend.connects == []


async def test_proxy_public_target_goes_through_proxy(monkeypatch) -> None:
    transport, backend, factory_calls, seen = _proxied(monkeypatch)
    client = _client(transport)
    response = await client.get("https://data.example.com/x")
    response2 = await client.get("https://data.example.com/y")
    await client.aclose()
    assert response.content == response2.content == b"via-proxy"
    assert factory_calls == ["http://proxy.invalid:3128"]  # cached per proxy
    assert seen == ["https://data.example.com/x", "https://data.example.com/y"]
    assert backend.connects == []


async def test_no_proxy_host_goes_direct(monkeypatch) -> None:
    transport, backend, factory_calls, _seen = _proxied(monkeypatch, no_proxy="data.example.com")
    client = _client(transport)
    response = await client.get("https://data.example.com/x")
    await client.aclose()
    assert response.content == b"direct"
    assert factory_calls == []
    assert backend.connects == [("93.184.216.34", 443)]


# 10. Only http and https ------------------------------------------------------


async def test_non_http_scheme_is_refused() -> None:
    backend = _RecordingAsyncBackend([_response()])
    transport = _transport(backend)
    with pytest.raises(BlockedAddressError) as exc:
        await transport.handle_async_request(httpx.Request("GET", "file:///etc/hosts"))
    assert "fetches only http and https URLs" in str(exc.value)
    client = _client(transport)
    with pytest.raises(BlockedAddressError):
        await client.get("ftp://data.example.com/x")
    await client.aclose()
    assert backend.connects == []


# 11. Sync transport -------------------------------------------------------------


def test_sync_transport_blocks_loopback_and_serves_public() -> None:
    backend = _RecordingSyncBackend([_response(b"sync")])

    def resolver(host: str, port: int, timeout: Optional[float]) -> List[str]:
        return {"data.example.com": ["93.184.216.34"], "local.example": ["127.0.0.1"]}[host]

    transport = GuardedSyncTransport(
        _policy(), source=SOURCE, network_backend=backend, resolver=resolver
    )
    with httpx.Client(transport=transport) as client:
        with pytest.raises(BlockedAddressError):
            client.get("http://127.0.0.1:9/x")
        with pytest.raises(BlockedAddressError):
            client.get("http://local.example/x")
        response = client.get("https://data.example.com/x")
    assert response.content == b"sync"
    assert backend.connects == [("93.184.216.34", 443)]


def test_sync_transport_response_cap() -> None:
    backend = _RecordingSyncBackend([_response(b"x" * 2048, content_length=False)])
    transport = GuardedSyncTransport(
        _policy(),
        source=SOURCE,
        network_backend=backend,
        resolver=lambda host, port, timeout: ["93.184.216.34"],
        max_response_bytes=1024,
        limit_name="GEO_TEST_MAX_BYTES",
    )
    with httpx.Client(transport=transport) as client:
        with pytest.raises(ResponseTooLargeError):
            client.get("https://data.example.com/x")


# 12. positive_int_from_env --------------------------------------------------------


def test_positive_int_from_env_parsing() -> None:
    assert positive_int_from_env("GEO_TEST_LIMIT", 7, env={}, source=SOURCE) == 7
    assert positive_int_from_env("GEO_TEST_LIMIT", 7, env={"GEO_TEST_LIMIT": " "}, source=SOURCE) == 7
    assert positive_int_from_env("GEO_TEST_LIMIT", 7, env={"GEO_TEST_LIMIT": "4096"}, source=SOURCE) == 4096


@pytest.mark.parametrize("raw", ["abc", "0", "-5"])
def test_positive_int_from_env_rejects(raw: str) -> None:
    with pytest.raises(ValidationError) as exc:
        positive_int_from_env("GEO_TEST_LIMIT", 7, env={"GEO_TEST_LIMIT": raw}, source=SOURCE)
    assert "GEO_TEST_LIMIT" in str(exc.value)
    assert exc.value.detail == {"parameter": "GEO_TEST_LIMIT"}


# 13. The transports install on the installed httpx -----------------------------


async def test_transports_construct_with_hook_present() -> None:
    async_transport = GuardedAsyncTransport(source="x")
    sync_transport = GuardedSyncTransport(source="x")
    assert isinstance(async_transport._direct._pool._network_backend, _netguard._GuardedAsyncBackend)
    assert isinstance(sync_transport._direct._pool._network_backend, _netguard._GuardedSyncBackend)
    await async_transport.aclose()
    sync_transport.close()


def test_transport_fails_closed_without_hook(monkeypatch) -> None:
    class _NoHook:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._pool = object()

    monkeypatch.setattr(httpx, "AsyncHTTPTransport", _NoHook)
    monkeypatch.setattr(httpx, "HTTPTransport", _NoHook)
    with pytest.raises(RuntimeError, match="network-backend hook"):
        GuardedAsyncTransport(source="x")
    with pytest.raises(RuntimeError, match="network-backend hook"):
        GuardedSyncTransport(source="x")


def test_policy_from_process_environment(monkeypatch) -> None:
    monkeypatch.setenv(ALLOW_PRIVATE_HOSTS_ENV, "minio.local")
    assert GuardedAsyncTransport(source="x")._policy.hosts == frozenset({"minio.local"})
    monkeypatch.setenv(ALLOW_PRIVATE_HOSTS_ENV, "*")
    with pytest.raises(ValidationError):
        GuardedAsyncTransport(source="x")
