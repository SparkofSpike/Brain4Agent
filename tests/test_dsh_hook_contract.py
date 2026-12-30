"""Read the DSH hook bridge's source and assert the claim D-079 now makes.

The claim is narrow and checkable: `dsh-hooks-claude-code` forwards a Claude Code
`hooks.json`, and its codec takes injected context only from
`hookSpecificOutput.additionalContext` -- plain stdout is kept in a field and
never read. If that changes, D-079's "plain text injects nothing here" stops
being true and this test fails, which is the point.

Skipped when DSH is not installed on this machine: the assertion is about a
specific third-party tree, not about this repository.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

DSH_ROOTS = [
    Path(r"D:\DSH"),
    Path(os.path.expanduser("~")) / ".dsh",
    Path(os.path.expanduser("~")) / "dsh",
]


def _find_protocol() -> Path | None:
    for root in DSH_ROOTS:
        pkg = root / "node_modules" / "@deepseek-ai" / "dsh-hook-protocol" / "lib" / "index.js"
        if pkg.is_file():
            return pkg
    return None


PROTOCOL = _find_protocol()


def _bridge(r: Path) -> Path:
    return r / "node_modules" / "@deepseek-ai" / "dsh-hooks-claude-code" / "lib" / "index.js"


BRIDGE = next((p for p in map(_bridge, DSH_ROOTS) if p.is_file()), None)

pytestmark = pytest.mark.skipif(
    PROTOCOL is None or BRIDGE is None,
    reason="DSH is not installed here; this checks a third-party tree",
)


def source() -> str:
    assert PROTOCOL is not None
    return PROTOCOL.read_text(encoding="utf-8", errors="replace")


def bridge_source() -> str:
    assert BRIDGE is not None
    return BRIDGE.read_text(encoding="utf-8", errors="replace")


class TestContextComesFromJsonOnly:
    def test_additional_context_is_read_from_hook_specific_output(self) -> None:
        text = source()
        assert 'str(hso, "additionalContext")' in text, (
            "the codec no longer reads additionalContext from hookSpecificOutput"
        )

    def test_plain_stdout_is_kept_but_never_promoted_to_context(self) -> None:
        """The whole finding in one assertion.

        `parseHookOutput` stores the trimmed output as `output.stdout`; if some
        later code started turning that into context, a plain-text hook would
        begin working and D-079's DSH section would be wrong.
        """
        text = source()
        assert "stdout: trimmedOut" in text, "the codec stopped recording stdout at all"
        merge = text[text.index("function mergeHookOutputs") :]
        assert "out.stdout" not in merge, (
            "mergeHookOutputs now reads stdout -- re-check D-079 before trusting the "
            "claim that plain text injects nothing on DSH"
        )

    def test_bridge_supports_user_prompt_submit(self) -> None:
        assert "UserPromptSubmit" in bridge_source()

    def test_bridge_payload_uses_the_prompt_field(self) -> None:
        """The input half does match, which is why only the output half differs."""
        text = bridge_source()
        assert "function promptPayload" in text
        seg = text[text.index("function promptPayload") :][:220]
        assert "prompt:" in seg
