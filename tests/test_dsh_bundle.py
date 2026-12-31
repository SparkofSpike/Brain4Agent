"""The DSH bundle and market index have to stay valid against DSH's own rules.

Two shipped artifacts:

  integrations/dsh/bundle/   the profile bundle -- package.json + a patch
  integrations/dsh/index/    the market index that lists it

Neither is checked by `ruff` or by the Python tests, and a malformed one fails
late: the index parses, the entry appears in Discover, the install succeeds, and
then the bundle fails to apply because the patch path is wrong or the package it
names does not exist. So the checks run DSH's own parser rather than a
re-implementation of it.

Everything skips when DSH is not installed: these are assertions about a
third-party tree, not about this repository's Python.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BUNDLE_DIR = REPO_ROOT / "integrations" / "dsh" / "bundle"
INDEX_FILE = REPO_ROOT / "integrations" / "dsh" / "index" / "index.json"

DSH_ROOTS = [
    Path(r"D:\DSH"),
    Path(os.path.expanduser("~")) / ".dsh",
    Path(os.path.expanduser("~")) / "dsh",
]

DSH_ROOT = next(
    (r for r in DSH_ROOTS if (r / "node_modules" / "@deepseek-ai" / "dsh").exists()), None
)
MARKET_INDEX = next(
    (r / "node_modules" / "@deepseek-ai" / "dsh-plugin-market-index" for r in DSH_ROOTS),
    None,
)
HAVE_DSH = DSH_ROOT is not None and MARKET_INDEX is not None and MARKET_INDEX.exists()


# --------------------------------------------------------------------------- #
# Structure: checkable without DSH installed
# --------------------------------------------------------------------------- #


class TestBundleManifest:
    def test_package_json_parses(self) -> None:
        json.loads((BUNDLE_DIR / "package.json").read_text(encoding="utf-8"))

    def test_declares_a_bundle_patch(self) -> None:
        """Without `dsh.bundle.patch` DSH installs the package as a plain
        dependency and never applies it -- no error, just no plugin."""
        pkg = json.loads((BUNDLE_DIR / "package.json").read_text(encoding="utf-8"))
        assert pkg["dsh"]["bundle"]["patch"] == "./cordis.patch.yml"
        assert pkg["dsh"]["manifestVersion"] == 1

    def test_patch_file_is_shipped(self) -> None:
        pkg = json.loads((BUNDLE_DIR / "package.json").read_text(encoding="utf-8"))
        patch = BUNDLE_DIR / pkg["dsh"]["bundle"]["patch"]
        assert patch.is_file()
        # `files` in package.json decides what npm publishes; a patch omitted
        # there exists in the repo and is missing from the tarball.
        assert pkg["dsh"]["bundle"]["patch"].lstrip("./") in pkg["files"]

    def test_entry_module_is_empty(self) -> None:
        """The bundle carries no logic on purpose (D-080).

        `dsh-mcp-client` starts the Python server; a non-empty entry module
        would mean somebody moved retrieval into JavaScript, which is the thing
        this design exists to avoid.
        """
        body = (BUNDLE_DIR / "index.js").read_text(encoding="utf-8").strip()
        assert body == "export {};", body

    def test_patch_registers_an_mcp_client(self) -> None:
        text = (BUNDLE_DIR / "cordis.patch.yml").read_text(encoding="utf-8")
        assert "@deepseek-ai/dsh-mcp-client" in text
        assert "brain4agent.mcp_server" in text
        assert "serverName:" in text

    def test_patch_does_not_pin_a_database_path(self) -> None:
        """A hard-coded store would be one machine's, and two stores is D-031.

        The env entry must come from the environment, which leaves the per-user
        default in place when it is unset.
        """
        text = (BUNDLE_DIR / "cordis.patch.yml").read_text(encoding="utf-8")
        env_lines = [ln for ln in text.splitlines() if "BRAIN4AGENT_DB" in ln and ":" in ln]
        assert env_lines, "the patch should mention BRAIN4AGENT_DB so it can be overridden"
        for line in env_lines:
            assert "process.env.BRAIN4AGENT_DB" in line, line


class TestMarketIndex:
    def test_parses_as_json(self) -> None:
        json.loads(INDEX_FILE.read_text(encoding="utf-8"))

    def test_format_is_one(self) -> None:
        data = json.loads(INDEX_FILE.read_text(encoding="utf-8"))
        assert data["format"] == 1

    def test_category_is_declared_before_it_is_used(self) -> None:
        """DSH's parser rejects a plugin whose category id has no declaration."""
        data = json.loads(INDEX_FILE.read_text(encoding="utf-8"))
        declared = set(data["metadata"]["categories"])
        for plugin in data["plugins"]:
            category = plugin.get("metadata", {}).get("category")
            if category is not None:
                assert category in declared, category

    def test_entry_name_matches_the_bundle_manifest(self) -> None:
        """The index name is the install id; the manifest name is what DSH loads.

        If they diverge, `install` succeeds under one name and the profile layer
        registers under another.
        """
        index = json.loads(INDEX_FILE.read_text(encoding="utf-8"))
        pkg = json.loads((BUNDLE_DIR / "package.json").read_text(encoding="utf-8"))
        names = [p["name"] for p in index["plugins"]]
        assert pkg["name"] in names, (pkg["name"], names)

    def test_listed_version_matches_the_manifest(self) -> None:
        index = json.loads(INDEX_FILE.read_text(encoding="utf-8"))
        pkg = json.loads((BUNDLE_DIR / "package.json").read_text(encoding="utf-8"))
        entry = next(p for p in index["plugins"] if p["name"] == pkg["name"])
        versions = [v["version"] for v in entry["versions"]]
        assert pkg["version"] in versions, (pkg["version"], versions)

    def test_source_is_npm(self) -> None:
        """npm is the source that makes the entry installable without a commit pin."""
        index = json.loads(INDEX_FILE.read_text(encoding="utf-8"))
        for plugin in index["plugins"]:
            for version in plugin["versions"]:
                assert version["source"]["type"] == "npm"


# --------------------------------------------------------------------------- #
# Behaviour: DSH's own parser, when it is installed
# --------------------------------------------------------------------------- #

needs_dsh = pytest.mark.skipif(not HAVE_DSH, reason="DSH not installed here")


@needs_dsh
def test_dsh_validator_accepts_both_artifacts() -> None:
    """Run the shipped index through `parseMarketIndex` and resolve the install.

    A probe is written inside the DSH tree because node walks *up* from the
    script directory to find node_modules, so a probe in the temp directory
    cannot reach it.
    """
    assert DSH_ROOT is not None
    probe = DSH_ROOT / "__b4a_bundle_probe.mjs"
    probe.write_text(
        """
import { readFileSync } from 'node:fs'
import { parseMarketIndex, marketInstallTarget } from '@deepseek-ai/dsh-plugin-market-index'
const [indexPath, bundlePkgPath] = process.argv.slice(2)
const index = JSON.parse(readFileSync(indexPath, 'utf8'))
const parsed = parseMarketIndex(index, 'https://example.com/index.json')
const pkg = JSON.parse(readFileSync(bundlePkgPath, 'utf8'))
const entry = parsed.plugins.find((p) => p.name === pkg.name)
if (!entry) throw new Error('index does not list ' + pkg.name)
const version = entry.versions.find((v) => v.version === pkg.version)
if (!version) throw new Error('index does not list version ' + pkg.version)
process.stdout.write(JSON.stringify(marketInstallTarget(entry.name, version)))
""",
        encoding="utf-8",
    )
    try:
        r = subprocess.run(
            ["node", str(probe), str(INDEX_FILE), str(BUNDLE_DIR / "package.json")],
            cwd=str(DSH_ROOT),
            capture_output=True,
            timeout=120,
        )
    finally:
        probe.unlink(missing_ok=True)
    assert r.returncode == 0, r.stderr.decode("utf-8", errors="replace")[:600]
    target = json.loads(r.stdout.decode("utf-8"))
    assert target["spec"] == "brain4agent-dsh@0.5.0"
