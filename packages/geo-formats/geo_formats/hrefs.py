"""Which hrefs ``validate_format`` reads, and how (security review 0-P1).

``validate_format`` opens an href chosen by the agent. Without limits that is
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
    "classify_href",
    "fetched_copy",
    "local_file_problem",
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
    "href must be a local file path, a file:// URI, an s3:// URI or an "
    "http(s):// URL"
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


def classify_href(href: str, *, source: str = _SOURCE) -> Tuple[str, str]:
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
    raise ValidationError(_HREF_FORMS, source=source, detail={"parameter": "href"})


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
