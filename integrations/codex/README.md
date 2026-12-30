# Codex CLI

Codex supports MCP servers and has **no prompt hook**. That is a client
capability boundary, not a gap in Brain4Agent — so the integration is pull-only
here, and this file says so rather than implying more.

## MCP server (pull)

```sh
codex mcp add brain4agent --env BRAIN4AGENT_DB=/path/to/brain.db \
  -- python -X utf8 -m brain4agent.mcp_server
```

Verify with `codex mcp list`; `brain4agent` should appear with a command and no
error on `codex mcp get brain4agent`.

Equivalently, by hand in `~/.codex/config.toml`:

```toml
[mcp_servers.brain4agent]
command = "python"
args = ["-X", "utf8", "-m", "brain4agent.mcp_server"]

[mcp_servers.brain4agent.env]
BRAIN4AGENT_DB = "C:\\path\\to\\brain.db"
```

The path is a TOML basic string, so each backslash is doubled. A literal string
(a single-quoted value) needs no doubling and is the safer habit on Windows.

Leave `BRAIN4AGENT_DB` out to use the per-user default
(`%LOCALAPPDATA%\brain4agent\brain.db` on Windows,
`~/Library/Application Support/brain4agent/brain.db` on macOS,
`$XDG_DATA_HOME/brain4agent/brain.db` on Linux).

## What you do not get: proactive recall

Codex has no event that can rewrite or extend a prompt before the model sees it.
Its `config.toml` exposes `notify`, but that is a *turn-ended* callback: the
program receives a notification after the fact and cannot influence the prompt.

So on Codex, Brain4Agent is available when the agent asks for it. If you want
memory injected automatically, that is a Claude Code or CodeWhale feature, and
`integrations/claude-code/` or `integrations/codewhale/` is where it lives.

## Skill (agent decides when)

A skill needs no MCP registration and no client restart:

```sh
cp -r integrations/skills/brain4agent ~/.codex/skills/
```

The skill drives the CLI, so it assumes `brain4agent` is importable:

```sh
pip install "Brain4Agent[precise]"
```

Both routes reach the same code, so a fix in `src/` reaches both.
