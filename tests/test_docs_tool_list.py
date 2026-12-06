"""Every document that lists the MCP tools must list all of them.

This drift has now happened three times: 8df9a71 fixed one round, then
integrations/README.md was still missing three tools, and by 2026-12-06 the
zh-CN, ja and ko READMEs each still listed ten while the server had twelve. The
last one survived because this test only checked the English README -- a
localized copy is exactly the file nobody re-reads when a tool is added.

A human re-reading nine files before every release is exactly the check that
gets skipped, so it is a test instead.

The source of truth is mcp_server.py's tool table, not a hand-kept list here.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

# Documents whose job is to tell a reader what the server offers. Every
# translation counts: a localized README that lags by three tools tells a reader
# in that language that the server does less than it does, and it is the copy
# least likely to be updated when a tool is added.
TOOL_LISTING_DOCS = [
    "README.md",
    "README.zh-CN.md",
    "README.ja.md",
    "README.ko.md",
    "FOR_AGENTS.md",
    "integrations/README.md",
    "integrations/skills/brain4agent/SKILL.md",
]


def server_tools() -> set[str]:
    """Ask the server itself, so the test cannot drift from the implementation."""
    result = subprocess.run(
        [sys.executable, "-X", "utf8", "-m", "brain4agent.mcp_server", "--list-tools"],
        cwd=REPO,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
    )
    if result.returncode == 0 and result.stdout.strip():
        return {tool["name"] for tool in json.loads(result.stdout)}

    # Fallback: parse the schema table out of the source.
    source = (REPO / "src" / "brain4agent" / "mcp_server.py").read_text(encoding="utf-8")
    return set(re.findall(r'"name":\s*"(b4a_[a-z_]+)"', source))


@pytest.mark.parametrize("doc", TOOL_LISTING_DOCS)
def test_doc_lists_every_tool(doc: str) -> None:
    text = (REPO / doc).read_text(encoding="utf-8")
    mentioned = set(re.findall(r"\bb4a_[a-z_]+\b", text))
    missing = server_tools() - mentioned
    assert not missing, (
        f"{doc} omits {sorted(missing)}. Every document that lists tools must "
        f"list all of them, or a reader learns the server has fewer capabilities "
        f"than it has."
    )


def test_the_listed_documents_all_exist() -> None:
    """A renamed README must fail loudly, not silently drop out of the check."""
    missing = [doc for doc in TOOL_LISTING_DOCS if not (REPO / doc).is_file()]
    assert missing == [], f"TOOL_LISTING_DOCS names files that do not exist: {missing}"


def test_every_readme_is_covered() -> None:
    """Discover the translations rather than trusting the list above.

    The point is to catch a README added later: if someone writes README.fr.md
    it gets checked the moment it exists, instead of waiting for a reader to
    notice that it lists seven tools.
    """
    on_disk = {p.name for p in REPO.glob("README*.md")}
    listed = {doc for doc in TOOL_LISTING_DOCS if doc.startswith("README")}
    unlisted = on_disk - listed
    assert unlisted == set(), (
        f"README variants not covered by TOOL_LISTING_DOCS: {sorted(unlisted)}"
    )
