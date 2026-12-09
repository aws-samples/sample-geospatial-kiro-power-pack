"""The default install provides everything ``lookup_embeddings`` needs.

``lookup_embeddings``' default reader needs ``pyarrow``. The Power installs this
server with the path-based ``uvx --from ./packages/geo-foundation-models
geo-foundation-models`` command (dependency-confusion hardening: none of the
pack's packages are on PyPI), which installs no extras, so ``pyarrow`` must be a
core dependency. The ``clay-lookup`` extra stays as a backwards-compatible
alias, and the install command must stay byte-identical across the manifest,
the server's ``INSTALL_COMMAND`` and the Hub's ``install_command()``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    tomllib = pytest.importorskip("tomli")

from geo_foundation_models.server import INSTALL_COMMAND

_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = Path(__file__).resolve().parents[3]
_PYPROJECT = _PACKAGE_ROOT / "pyproject.toml"
_MANIFEST = _REPO_ROOT / "bundle-manifest.json"

_EXPECTED_COMMAND = (
    "uvx --from ./packages/geo-foundation-models geo-foundation-models"
)


def _project() -> dict:
    return tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))["project"]


def _requirement_name(requirement: str) -> str:
    return re.split(r"[\s<>=!~;\[]", requirement, maxsplit=1)[0].lower()


def test_pyarrow_is_a_core_dependency():
    project = _project()
    core = {_requirement_name(r): r for r in project["dependencies"]}
    assert "pyarrow" in core, "pyarrow must be installed by the default install"
    # No environment marker or extra: the default install always gets it.
    assert ";" not in core["pyarrow"]
    # The extra is kept as a backwards-compatible alias.
    extras = project["optional-dependencies"]
    assert "clay-lookup" in extras
    assert [_requirement_name(r) for r in extras["clay-lookup"]] == ["pyarrow"]


def test_install_command_unchanged_and_path_based():
    manifest = json.loads(_MANIFEST.read_text(encoding="utf-8"))
    entry = next(s for s in manifest["servers"] if s["name"] == "geo-foundation-models")
    assert entry["uvx"] == _EXPECTED_COMMAND
    assert INSTALL_COMMAND == _EXPECTED_COMMAND
    # No extra is carried in the command (no "[clay-lookup]", no --with).
    assert "[" not in INSTALL_COMMAND and "--with" not in INSTALL_COMMAND

    installation = pytest.importorskip("kiro_geospatial.installation")
    assert installation.install_command("geo-foundation-models") == _EXPECTED_COMMAND
