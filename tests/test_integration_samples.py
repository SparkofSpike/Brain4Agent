"""The shipped Claude Code and Codex samples have to stay runnable, not
illustrative.

A config sample that does not parse is worse than no sample: the user copies it,
the client silently ignores the file, and the hook never fires. That failure is
indistinguishable from "nothing matched", which is the failure mode
`docs/migrating-from-nmem.md` warns about.

These checks are deliberately structural. They cannot prove Claude Code accepts
the file, only that the file is what the docs claim it is: a `UserPromptSubmit`
command hook that runs `recall-hook --format claude-code`.
"""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CLAUDE_HOOKS = REPO_ROOT / "integrations" / "claude-code" / "hooks.json"
CLAUDE_README = REPO_ROOT / "integrations" / "claude-code" / "README.md"
CODEX_README = REPO_ROOT / "integrations" / "codex" / "README.md"
MIGRATION = REPO_ROOT / "docs" / "migrating-from-nmem.md"


class TestClaudeCodeHooksJson:
    def test_parses_as_json(self) -> None:
        json.loads(CLAUDE_HOOKS.read_text(encoding="utf-8"))

    def test_has_no_keys_beyond_hooks(self) -> None:
        """Claude Code may reject unknown top-level keys.

        Comments live in the README next to this file rather than as `_comment`
        keys, so a client that validates strictly still loads it.
        """
        data = json.loads(CLAUDE_HOOKS.read_text(encoding="utf-8"))
        assert set(data) == {"hooks"}

    def test_registers_a_user_prompt_submit_command(self) -> None:
        data = json.loads(CLAUDE_HOOKS.read_text(encoding="utf-8"))
        groups = data["hooks"]["UserPromptSubmit"]
        assert len(groups) == 1
        handlers = groups[0]["hooks"]
        assert len(handlers) == 1
        handler = handlers[0]
        assert handler["type"] == "command"
        assert isinstance(handler["timeout"], int)
        assert handler["timeout"] >= 20  # a cold start plus retrieval

    def test_command_requests_the_claude_code_format(self) -> None:
        """Without `--format claude-code` the hook answers in CodeWhale's form.

        Claude Code would then append the JSON envelope as context, which is
        worse than injecting nothing.
        """
        data = json.loads(CLAUDE_HOOKS.read_text(encoding="utf-8"))
        command = data["hooks"]["UserPromptSubmit"][0]["hooks"][0]["command"]
        assert "recall-hook" in command
        assert "--format claude-code" in command

    def test_command_does_not_carry_a_relative_db_path(self) -> None:
        """A hook runs in whatever workspace is active (D-070).

        A relative `--db` would mean one store per project, each looking
        correctly installed and empty.
        """
        data = json.loads(CLAUDE_HOOKS.read_text(encoding="utf-8"))
        command = data["hooks"]["UserPromptSubmit"][0]["hooks"][0]["command"]
        assert "--db" not in command


class TestCodexTomlShape:
    """The README's TOML block must parse, including the Windows path form."""

    def test_readme_toml_block_parses(self) -> None:
        text = CODEX_README.read_text(encoding="utf-8")
        start = text.index("```toml")
        end = text.index("```", start + len("```toml"))
        block = text[start + len("```toml") : end]
        parsed = tomllib.loads(block)
        server = parsed["mcp_servers"]["brain4agent"]
        assert server["command"] == "python"
        assert "brain4agent.mcp_server" in server["args"]

    def test_readme_says_codex_has_no_hook(self) -> None:
        """The honesty clause. If Codex ever ships a hook, this test should fail
        so the claim is revisited rather than silently left stale."""
        text = CODEX_README.read_text(encoding="utf-8").lower()
        assert "no prompt hook" in text or "no hook" in text


class TestClaudeCodeReadme:
    def test_names_the_required_format_flag(self) -> None:
        text = CLAUDE_README.read_text(encoding="utf-8")
        assert "--format claude-code" in text

    def test_warns_about_exit_code_2(self) -> None:
        """Claude Code treats exit 2 as "block this prompt".

        If this warning ever leaves the docs, the next person editing the hook
        will not know a crash can cost the user their message.
        """
        text = CLAUDE_README.read_text(encoding="utf-8")
        assert "exit 2" in text

    def test_mcp_command_is_a_real_subcommand(self) -> None:
        text = CLAUDE_README.read_text(encoding="utf-8")
        assert "claude mcp add" in text
        assert "brain4agent.mcp_server" in text


class TestMigrationDoc:
    def test_exists_and_covers_both_layers(self) -> None:
        text = MIGRATION.read_text(encoding="utf-8")
        assert "nmem" in text
        assert "mcp" in text.lower()
        assert "hook" in text.lower()

    def test_warns_against_running_both(self) -> None:
        text = MIGRATION.read_text(encoding="utf-8")
        assert "Do not run both" in text or "do not run both" in text.lower()

    @pytest.mark.parametrize("client", ["claude", "codex"])
    def test_names_the_inspection_command(self, client: str) -> None:
        text = MIGRATION.read_text(encoding="utf-8")
        assert f"{client} mcp list" in text
