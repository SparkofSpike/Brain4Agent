# Claude Code

Two ways in, and they are not alternatives — use both.

## MCP server (pull)

The 13 `b4a_*` tools, available as tool calls. Register once:

```sh
claude mcp add brain4agent -e BRAIN4AGENT_DB=/path/to/brain.db \
  -- python -X utf8 -m brain4agent.mcp_server
```

Drop `-e BRAIN4AGENT_DB=...` to use the per-user default
(`%LOCALAPPDATA%\brain4agent\brain.db` on Windows,
`~/Library/Application Support/brain4agent/brain.db` on macOS,
`$XDG_DATA_HOME/brain4agent/brain.db` on Linux). One store per user is what
makes recall work across projects.

Verify with `claude mcp list`; the server should show `Connected`.

## `UserPromptSubmit` hook (push)

MCP is pull-only: a server cannot volunteer a memory, so the agent only sees one
when it thinks to ask. A hook closes that gap by appending memory to the prompt
before the model reads it.

Copy `hooks.json` into your settings, merging the `hooks` key:

- `~/.claude/settings.json` — all projects
- `.claude/settings.json` — one project, committable
- `.claude/settings.local.json` — one project, gitignored

```sh
# inspect what the merge should look like
cat hooks.json
```

In a session, `/hooks` shows what is registered.

### Why `--format claude-code` is not optional

`recall-hook` speaks two contracts. CodeWhale's `message_submit` answers with
`{"text": "<memory>\n\n<original>"}` — a *replacement*. Claude Code's
`UserPromptSubmit` has no replacement mechanism; it appends plain-text stdout as
extra context. Point the CodeWhale form at this event and the JSON literal
becomes the context, which is worse than nothing.

| | CodeWhale | Claude Code |
|---|---|---|
| stdin field | `text` | `prompt` |
| stdout | `{"text": ...}` | plain text |
| replaces the prompt | yes | no |
| exit 2 | ignored | **blocks the prompt** |

That last row is the one that can hurt. Claude Code reserves exit 2 for "reject
this prompt", so a hook that dies that way costs the user their message.
`recall-hook` exits 0 on every path — including unreadable input, a missing
database and a payload in the wrong shape — and declines by printing nothing.
`tests/test_recall_hook_claude_code.py` asserts exit 0 on each of those.

### Cost

Measured on the reference machine: 2902 ms per prompt for the `python -m` form.
Claude Code's `UserPromptSubmit` default timeout is 30 s, so there is headroom;
the shipped `hooks.json` sets it explicitly anyway.

The hook is silent when nothing matches, which is the common case, so most turns
pay only the process start.

## Which store does it read?

`BRAIN4AGENT_DB` overrides everything. Without it the CLI uses the per-user
default — absolute, not `./brain.db`, so a hook that runs in whatever workspace
is active still finds one database.

If you also run the `b4a` MCP server, point both at the same file. Two stores is
the failure D-031 records: the agent asks one, is told "not in memory", and the
memory was in the other.

## Migrating from `neural-memory`

If your settings still reference `nmem-hook-*` commands or an `nmem-mcp` server,
see `docs/migrating-from-nmem.md`. Leaving both configured is the same D-031
failure, one layer up: the agent queries the deprecated store and reports
"no such memory" for something b4a has.
