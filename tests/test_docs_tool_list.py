"""Every document that lists the MCP tools must list all of them.

This drift has now happened twice (8df9a71 fixed one round, and integrations/
README.md was still missing three tools afterwards). A human re-reading five
files before every release is exactly the kind of check that gets skipped, so
it is a test instead.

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

# Documents whose job is to tell a reader what the server offers.
TOOL_LISTING_DOCS = [
    "README.md",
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
