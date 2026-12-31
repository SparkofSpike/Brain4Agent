"""Read the DSH tree and assert what D-079 / D-080 claim about it.

Two separate claims, both narrow and checkable:

  D-079/D-077: `dsh-hooks-claude-code` takes injected context from
  `hookSpecificOutput.additionalContext` only -- plain stdout is kept in a field
  and never read. Re-verified against `dsh-hook-protocol` 0.4.0-rc.2 after the
  upgrade, so this test guards the *conclusion*, not the version that produced it.

  D-080: 0.4 ships a plugin market, and its index validator accepts a hand-
  written format-1 document and emits an npm install spec.

Skipped when DSH is not installed: the assertion is about a specific third-party
tree, not about this repository. The hook packages are optional in 0.4, so a
missing bridge is a skip rather than a failure.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

DSH_ROOTS = [
    Path(r"D:\DSH"),
    Path(os.path.expanduser("~")) / ".dsh",
    Path(os.path.expanduser("~")) / "dsh",
]


def _first_existing(*parts: str) -> Path | None:
    for root in DSH_ROOTS:
        p = root.joinpath(*parts)
        if p.exists():
            return p
    return None


def _pkg_dir(name: str) -> Path | None:
    return _first_existing("node_modules", "@deepseek-ai", name)


PROTOCOL = _pkg_dir("dsh-hook-protocol")
BRIDGE = _pkg_dir("dsh-hooks-claude-code")
MARKET_INDEX = _pkg_dir("dsh-plugin-market-index")
DSH_ROOT = _first_existing("node_modules", "@deepseek-ai", "dsh")


def _version(pkg: Path | None) -> str | None:
    if pkg is None:
        return None
    try:
        return json.loads((pkg / "package.json").read_text(encoding="utf-8"))["version"]
    except (OSError, KeyError, ValueError):
        return None


# --------------------------------------------------------------------------- #
# Hook contract (D-077 / D-079)
# --------------------------------------------------------------------------- #

hook_needed = pytest.mark.skipif(
    PROTOCOL is None or BRIDGE is None,
    reason="DSH hook packages not installed (optional in 0.4)",
)


def protocol_source() -> str:
    assert PROTOCOL is not None
    return (PROTOCOL / "lib" / "index.js").read_text(encoding="utf-8", errors="replace")


def bridge_source() -> str:
    assert BRIDGE is not None
    return (BRIDGE / "lib" / "index.js").read_text(encoding="utf-8", errors="replace")


@hook_needed
class TestContextComesFromJsonOnly:
    def test_additional_context_is_read_from_hook_specific_output(self) -> None:
        assert 'str(hso, "additionalContext")' in protocol_source(), (
            "the codec stopped reading additionalContext from hookSpecificOutput"
        )

    def test_plain_stdout_is_kept_but_never_promoted_to_context(self) -> None:
        """The whole finding in one assertion, on whichever version is installed.

        If upstream started promoting plain stdout to context, a plain-text hook
        would begin working and the `--format dsh` gap recorded in D-079 would
        close on its own. That would be good news worth a failing test.
        """
        text = protocol_source()
        assert "stdout: trimmedOut" in text, "the codec stopped recording stdout"
        merge = text[text.index("function mergeHookOutputs") :]
        assert "out.stdout" not in merge, (
            "mergeHookOutputs now reads stdout -- re-check D-079/D-080 before "
            "trusting the claim that plain text injects nothing on DSH"
        )

    def test_bridge_supports_user_prompt_submit(self) -> None:
        assert "UserPromptSubmit" in bridge_source()

    def test_bridge_payload_uses_the_prompt_field(self) -> None:
        """The input half matches; only the output half differs."""
        text = bridge_source()
        assert "function promptPayload" in text
        seg = text[text.index("function promptPayload") :][:220]
        assert "prompt:" in seg


# --------------------------------------------------------------------------- #
# Plugin market (D-080)
# --------------------------------------------------------------------------- #

market_needed = pytest.mark.skipif(
    MARKET_INDEX is None or DSH_ROOT is None,
    reason="DSH plugin-market packages not installed",
)


@market_needed
class TestPluginMarketExists:
    def test_dsh_is_0_4_or_later(self) -> None:
        """D-080's premise. Before 0.4 there was no market at all."""
        v = _version(DSH_ROOT)
        assert v is not None
        parts = v.split(".")
        major, minor = int(parts[0]), int(parts[1])
        assert (major, minor) >= (0, 4), f"market index needs DSH >= 0.4, found {v}"

    def test_market_bundle_is_shipped(self) -> None:
        assert _pkg_dir("dsh-experimental-plugin-market-bundle") is not None

    def test_index_validator_exports_install_target(self) -> None:
        src = (MARKET_INDEX / "src" / "index.ts").read_text(encoding="utf-8", errors="replace")
        assert "export function marketInstallTarget" in src
        assert "export function parseMarketIndex" in src

    def test_npm_source_becomes_a_plain_npm_spec(self) -> None:
        """D-080's claim that the index takes npm directly.

        If npm sources stopped mapping to `name@version`, the one entry we could
        realistically publish would stop being installable.
        """
        src = (MARKET_INDEX / "src" / "index.ts").read_text(encoding="utf-8", errors="replace")
        seg = src[src.index("export function marketInstallTarget") :][:600]
        assert "type === 'npm'" in seg
        assert "`${name}@${version.version}`" in seg


@market_needed
def test_end_to_end_index_parse(tmp_path: Path) -> None:
    """A hand-written format-1 index must parse and yield an npm spec.

    This is the check D-080 quotes. It runs node against the installed tree, so a
    format change fails here rather than in a user's Discover tab.
    """
    assert DSH_ROOT is not None
    # Node resolves `node_modules` by walking *up* from the script's directory, so
    # a probe in the temp directory cannot reach the DSH tree's node_modules.
    # DSH root and remove it afterwards.
    script = DSH_ROOT.parent.parent / f"__probe_{tmp_path.name}.mjs"
    try:
        _write_probe(script)
    except OSError as exc:  # noqa: PERF203 - a read-only install is a skip
        pytest.skip(f"cannot write a probe into the DSH tree: {exc}")
    try:
        r = subprocess.run(
            ["node", str(script)],
            cwd=str(DSH_ROOT.parent.parent),
            capture_output=True,
            timeout=120,
        )
    finally:
        script.unlink(missing_ok=True)
    assert r.returncode == 0, r.stderr.decode("utf-8", errors="replace")[:600]
    assert json.loads(r.stdout.decode("utf-8")) == {"spec": "brain4agent@0.5.0"}


def _write_probe(script: Path) -> None:
    script.write_text(
        """
import { parseMarketIndex, marketInstallTarget } from '@deepseek-ai/dsh-plugin-market-index'
const index = {
  format: 1,
  name: 'brain4agent-index',
  title: { en: 'Brain4Agent' },
  metadata: { categories: { memory: { title: { en: 'Memory' } } } },
  plugins: [{
    name: 'brain4agent',
    metadata: { category: 'memory', keywords: ['memory'] },
    versions: [{
      version: '0.5.0',
      publishTimestamp: 1766361600,
      source: { type: 'npm' },
      engines: { dsh: '>=0.4.0-rc.2' },
    }],
  }],
}
const parsed = parseMarketIndex(index, 'https://example.com/index.json')
const target = marketInstallTarget(parsed.plugins[0].name, parsed.plugins[0].versions[0])
process.stdout.write(JSON.stringify(target))
""",
        encoding="utf-8",
    )
