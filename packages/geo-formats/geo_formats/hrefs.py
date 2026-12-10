"""Which hrefs geo-formats reads and writes, and how (security review 0-P1).

``validate_format``, ``to_cog`` and ``to_geoparquet`` open hrefs chosen by the
agent. Without limits that is
a way to make the server read things it should not:

* a local "file" that is a device, FIFO or directory (``/dev/stdin`` blocks the
  stdio server and swallows the next MCP request), or a GDAL ``/vsi...``
  string that makes GDAL fetch a URL itself;
* an ``s3://`` object read with the host's ambient AWS credentials;
* an ``http(s)://`` URL on the host's own network (loopback services,
  instance metadata, private ranges);
* another URI scheme (``gs://``, ``az://``, ``hdfs://``) that makes pyarrow or
  GDAL go looking for cloud credentials.

This module classifies an href and supplies the pieces the validator uses:

* **Local paths and ``file://`` URIs** must name an existing *regular* file
  (``os.stat``, following symlinks). Validating a file the agent just wrote is
  the main use of the tool, so local files stay allowed; everything else on the
  local filesystem is refused before rasterio or pyarrow sees it.
* **``s3://<bucket>/<key>``** is read anonymously (unsigned requests) unless an
  operator sets ``GEO_FORMATS_USE_AWS_CREDENTIALS=true``.
* **``http(s)://``** is downloaded through the shared address guard
  (``GEO_ALLOW_PRIVATE_HOSTS`` lists the non-public hosts an operator allows),
  following redirects hop by hop through the guard, into a temporary file of at
  most ``GEO_FORMATS_MAX_DOWNLOAD_BYTES`` (default 512 MiB) that is always
  deleted afterwards.
* Any other scheme is refused with a :class:`~geo_common.errors.ValidationError`.

The conversion tools read their sources through :func:`source_copy`, which
applies the same rules and hands the reader a local regular file: an
``s3://`` or ``http(s)://`` source is first copied (anonymously, through the
guard, and size-capped) to a temporary file. Their outputs go through
:func:`classify_destination`: a local path (an existing one must be a regular
file, and GDAL ``/vsi...`` paths are refused) or ``s3://<bucket>/<key>``.
"""

from __future__ import annotations

import contextlib
import os
import posixpath
import re
import stat
import tempfile
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Iterator, Mapping, Optional, Tuple

import httpx

from geo_common.errors import ValidationError

from geo_formats._netguard import (
    AddressPolicy,
    GuardedSyncTransport,
    ResponseTooLargeError,
    positive_int_from_env,
)

__all__ = [
    "DEFAULT_MAX_DOWNLOAD_BYTES",
    "MAX_DOWNLOAD_BYTES_ENV",
    "USE_AWS_CREDENTIALS_ENV",
    "HrefPolicy",
    "classify_destination",
    "classify_href",
    "fetched_s3_copy",
    "fetched_copy",
    "local_file_problem",
    "source_copy",
]

#: Operator opt-in: read ``s3://`` hrefs with the host's AWS credentials.
USE_AWS_CREDENTIALS_ENV = "GEO_FORMATS_USE_AWS_CREDENTIALS"
#: Operator setting: the largest http(s) download ``validate_format`` makes.
MAX_DOWNLOAD_BYTES_ENV = "GEO_FORMATS_MAX_DOWNLOAD_BYTES"
#: Default download cap: 512 MiB.
DEFAULT_MAX_DOWNLOAD_BYTES = 536_870_912

_SOURCE = "geo-formats"
_TRUE = ("1", "true", "yes", "on")
_FALSE = ("", "0", "false", "no", "off")
_SUFFIX_RE = re.compile(r"^\.[A-Za-z0-9]{1,8}$")
_TEMP_PREFIX = "geo-formats-validate-"
_HREF_FORMS = (
    "{parameter} must be a local file path, a file:// URI, an s3:// URI or an "
    "http(s):// URL"
)
_DST_FORMS = (
    "{parameter} must be a local file path, a file:// URI or an "
    "s3://<bucket>/<key> URI"
)


def _bool_from_env(name: str, env: Mapping[str, str], *, source: str) -> bool:
    raw = env.get(name) or ""
    value = raw.strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    raise ValidationError(
        f"{name} must be true or false (1/0, yes/no, on/off), got {raw!r}",
        source=source,
        detail={"parameter": name},
    )


@dataclass(frozen=True)
class HrefPolicy:
    """Operator settings for the hrefs ``validate_format`` reads."""

    use_aws_credentials: bool = False
    max_download_bytes: int = DEFAULT_MAX_DOWNLOAD_BYTES
    address_policy: AddressPolicy = field(default_factory=AddressPolicy)

    @classmethod
    def from_env(
        cls, env: Optional[Mapping[str, str]] = None, *, source: str = _SOURCE
    ) -> "HrefPolicy":
        """Read the policy from ``env`` (default ``os.environ``).

        A malformed ``GEO_FORMATS_USE_AWS_CREDENTIALS``,
        ``GEO_FORMATS_MAX_DOWNLOAD_BYTES`` or ``GEO_ALLOW_PRIVATE_HOSTS``
        raises :class:`ValidationError` naming the variable.
        """
        values = env if env is not None else os.environ
        return cls(
            use_aws_credentials=_bool_from_env(
                USE_AWS_CREDENTIALS_ENV, values, source=source
            ),
            max_download_bytes=positive_int_from_env(
                MAX_DOWNLOAD_BYTES_ENV,
                DEFAULT_MAX_DOWNLOAD_BYTES,
                env=values,
                source=source,
            ),
            address_policy=AddressPolicy.from_env(values, source=source),
        )


def classify_href(
    href: str, *, source: str = _SOURCE, parameter: str = "href"
) -> Tuple[str, str]:
    """Return ``(kind, target)`` for ``href``.

    ``kind`` is ``"local"`` (``target`` is the filesystem path), ``"s3"`` or
    ``"http"`` (``target`` is ``href``). A plain path, a Windows drive path
    and a ``file://`` URI with an empty or ``localhost`` host are local. Any
    other scheme (``gs://``, ``az://``, ``hdfs://``, ``zip+https://``,
    ``ftp://`` ...) raises :class:`ValidationError`.
    """
    parts = urllib.parse.urlsplit(href)
    scheme = parts.scheme.lower()
    if not scheme or len(scheme) == 1:
        return "local", href
    if scheme == "file" and parts.netloc.lower() in ("", "localhost"):
        return "local", urllib.request.url2pathname(parts.path)
    if scheme == "s3":
        return "s3", href
    if scheme in ("http", "https"):
        return "http", href
    raise ValidationError(
        _HREF_FORMS.format(parameter=parameter),
        source=source,
        detail={"parameter": parameter},
    )


def local_file_problem(path: str) -> Optional[str]:
    """Return why ``path`` will not be read, or ``None`` for a regular file.

    Uses ``os.stat`` (following symlinks), which never opens the file, so a
    FIFO or device is refused without blocking.
    """
    try:
        info = os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        return "no such file"
    except ValueError:
        return "not a valid file path"
    except OSError as exc:
        return f"cannot access the file ({exc.strerror or type(exc).__name__})"
    if not stat.S_ISREG(info.st_mode):
        return "not a regular file; directories, devices, FIFOs and sockets are not read"
    return None


def _url_suffix(url: str) -> str:
    suffix = posixpath.splitext(urllib.parse.urlsplit(url).path)[1]
    return suffix if _SUFFIX_RE.match(suffix) else ""


@contextlib.contextmanager
def fetched_copy(
    url: str,
    *,
    policy: HrefPolicy,
    source: str = _SOURCE,
    transport: Optional[httpx.BaseTransport] = None,
) -> Iterator[str]:
    """Download ``url`` to a temporary file and yield its path.

    The request goes through :class:`GuardedSyncTransport` (``transport``
    replaces it in tests), so every connection, including each redirect hop,
    is checked against ``policy.address_policy``. More than
    ``policy.max_download_bytes`` decoded bytes raises
    :class:`ResponseTooLargeError`; an HTTP error status raises
    ``httpx.HTTPStatusError``. The file is deleted when the block exits.
    """
    limit = policy.max_download_bytes
    if transport is None:
        transport = GuardedSyncTransport(
            policy.address_policy,
            source=source,
            max_response_bytes=limit,
            limit_name=MAX_DOWNLOAD_BYTES_ENV,
        )
    fd, path = tempfile.mkstemp(prefix=_TEMP_PREFIX, suffix=_url_suffix(url))
    try:
        with os.fdopen(fd, "wb") as out:
            with httpx.Client(
                transport=transport, follow_redirects=True, timeout=30.0
            ) as client:
                with client.stream("GET", url) as response:
                    response.raise_for_status()
                    total = 0
                    for chunk in response.iter_bytes():
                        total += len(chunk)
                        if total > limit:
                            host = response.url.host
                            raise ResponseTooLargeError(
                                f"response from {host} is larger than {limit:,} "
                                f"bytes ({MAX_DOWNLOAD_BYTES_ENV})",
                                source=source,
                                detail={
                                    "host": host,
                                    "limit": limit,
                                    "setting": MAX_DOWNLOAD_BYTES_ENV,
                                },
                            )
                        out.write(chunk)
        yield path
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(path)


def classify_destination(
    dst: str, *, parameter: str = "dst_href", source: str = _SOURCE
) -> Tuple[str, str]:
    """Return ``(kind, target)`` for an output location, or raise.

    ``kind`` is ``"local"`` (``target`` is the filesystem path) or ``"s3"``
    (``target`` is ``dst``). Local outputs are written with the server's own
    file access, as before, but a path that already exists must be a regular
    file: writing to ``/dev/stdout`` or a FIFO would corrupt or block the MCP
    stdio channel. GDAL virtual paths (``/vsis3/...``, ``/vsicurl/...``) are
    refused. ``s3://`` outputs are written with the host's AWS credentials,
    because an anonymous write is not possible. Every other scheme raises
    :class:`ValidationError`.
    """
    parts = urllib.parse.urlsplit(dst)
    scheme = parts.scheme.lower()
    if not scheme or len(scheme) == 1:
        path = dst
    elif scheme == "file" and parts.netloc.lower() in ("", "localhost"):
        path = urllib.request.url2pathname(parts.path)
    elif scheme == "s3":
        if not parts.netloc or not parts.path.lstrip("/"):
            raise ValidationError(
                "%s must be s3://<bucket>/<key>" % parameter,
                source=source,
                detail={"parameter": parameter},
            )
        return "s3", dst
    else:
        raise ValidationError(
            _DST_FORMS.format(parameter=parameter),
            source=source,
            detail={"parameter": parameter},
        )
    if path.replace("\\", "/").lstrip().lower().startswith("/vsi"):
        raise ValidationError(
            "%s %r is a GDAL virtual path; write to a local file or an "
            "s3://<bucket>/<key> URI" % (parameter, dst),
            source=source,
            detail={"parameter": parameter},
        )
    try:
        info = os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        return "local", path
    except ValueError:
        raise ValidationError(
            "%s %r is not a valid file path" % (parameter, dst),
            source=source,
            detail={"parameter": parameter},
        ) from None
    except OSError:
        return "local", path  # the writer reports the real error
    if not stat.S_ISREG(info.st_mode):
        raise ValidationError(
            "%s %r exists and is not a regular file; directories, devices, "
            "FIFOs and sockets are not written" % (parameter, dst),
            source=source,
            detail={"parameter": parameter},
        )
    return "local", path


def _too_large(href: str, limit: int, *, source: str) -> ResponseTooLargeError:
    return ResponseTooLargeError(
        f"object {href} is larger than {limit:,} bytes ({MAX_DOWNLOAD_BYTES_ENV})",
        source=source,
        detail={"href": href, "limit": limit, "setting": MAX_DOWNLOAD_BYTES_ENV},
    )


@contextlib.contextmanager
def fetched_s3_copy(
    href: str,
    *,
    policy: HrefPolicy,
    source: str = _SOURCE,
    parameter: str = "href",
) -> Iterator[str]:
    """Copy the ``s3://<bucket>/<key>`` object to a temporary file and yield its path.

    The object is read through ``pyarrow.fs.S3FileSystem`` in the bucket's
    region, anonymously unless ``policy.use_aws_credentials`` is set. An
    object larger than ``policy.max_download_bytes`` raises
    :class:`ResponseTooLargeError` before it is read; any S3 failure raises
    :class:`ValidationError` naming ``parameter``. The file is deleted when
    the block exits.
    """
    import pyarrow.fs as pafs

    parts = urllib.parse.urlsplit(href)
    bucket, key = parts.netloc, parts.path.lstrip("/")
    detail = {"parameter": parameter, parameter: href}
    if not bucket or not key:
        raise ValidationError(
            "%s must be s3://<bucket>/<key>" % parameter, source=source, detail=detail
        )
    object_path = "%s/%s" % (bucket, key)
    limit = policy.max_download_bytes
    try:
        region = pafs.resolve_s3_region(bucket)
        if policy.use_aws_credentials:
            fs = pafs.S3FileSystem(region=region)
        else:
            fs = pafs.S3FileSystem(anonymous=True, region=region)
        info = fs.get_file_info(object_path)
    except (OSError, ValueError) as exc:
        raise ValidationError(
            "could not read %s %r: %s" % (parameter, href, str(exc) or type(exc).__name__),
            source=source,
            detail=detail,
        ) from exc
    if info.type != pafs.FileType.File:
        raise ValidationError(
            "could not read %s %r: no such object" % (parameter, href),
            source=source,
            detail=detail,
        )
    if info.size is not None and info.size > limit:
        raise _too_large(href, limit, source=source)
    fd, path = tempfile.mkstemp(prefix=_TEMP_PREFIX, suffix=_url_suffix(href))
    try:
        with os.fdopen(fd, "wb") as out:
            try:
                with fs.open_input_stream(object_path) as stream:
                    total = 0
                    while True:
                        chunk = stream.read(1 << 20)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > limit:
                            raise _too_large(href, limit, source=source)
                        out.write(chunk)
            except (OSError, ValueError) as exc:
                raise ValidationError(
                    "could not read %s %r: %s"
                    % (parameter, href, str(exc) or type(exc).__name__),
                    source=source,
                    detail=detail,
                ) from exc
        yield path
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(path)


@contextlib.contextmanager
def source_copy(
    href: str,
    *,
    parameter: str,
    policy: HrefPolicy,
    source: str = _SOURCE,
    transport: Optional[httpx.BaseTransport] = None,
) -> Iterator[str]:
    """Yield a local regular-file path holding the source at ``href``.

    The conversion tools read their sources through this. A local path or
    ``file://`` URI must name a regular file and is yielded as is. An
    ``s3://`` object is copied by :func:`fetched_s3_copy` and an
    ``http(s)://`` URL by :func:`fetched_copy` (address guard, redirects
    re-checked), both capped at ``policy.max_download_bytes``; the copy is
    deleted when the block exits. Other schemes, missing or non-regular local
    files, and failed downloads raise :class:`ValidationError` naming
    ``parameter``. A refused host raises
    :class:`~geo_formats._netguard.BlockedAddressError` and an oversized
    source :class:`ResponseTooLargeError`.
    """
    kind, target = classify_href(href, source=source, parameter=parameter)
    detail = {"parameter": parameter, parameter: href}
    if kind == "local":
        problem = local_file_problem(target)
        if problem is not None:
            raise ValidationError(
                "could not read %s %r: %s" % (parameter, href, problem),
                source=source,
                detail=detail,
            )
        yield target
        return
    with contextlib.ExitStack() as stack:
        if kind == "s3":
            path = stack.enter_context(
                fetched_s3_copy(href, policy=policy, source=source, parameter=parameter)
            )
        else:
            host = urllib.parse.urlsplit(href).hostname or href
            try:
                path = stack.enter_context(
                    fetched_copy(href, policy=policy, source=source, transport=transport)
                )
            except httpx.HTTPStatusError as exc:
                raise ValidationError(
                    "could not read %s %r: could not download %s: HTTP %d"
                    % (parameter, href, host, exc.response.status_code),
                    source=source,
                    detail=detail,
                ) from exc
            except (httpx.HTTPError, httpx.InvalidURL) as exc:
                raise ValidationError(
                    "could not read %s %r: could not download %s: %s"
                    % (parameter, href, host, str(exc) or type(exc).__name__),
                    source=source,
                    detail=detail,
                ) from exc
        yield path
