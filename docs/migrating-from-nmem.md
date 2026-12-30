# Migrating a client from `neural-memory` to b4a

`neural-memory` (nmem) is retired. Its usable memories were imported into
`b4a.db`, and the MCP entry is disabled. Leaving a client still pointed at nmem
is the failure D-031 records: the agent queries the deprecated store, is told
"no such memory", and the memory was in b4a the whole time.

There are two things to move, and they are independent: the **MCP server** and
the **hooks**.

## Check what a client is currently using

**Claude Code:**

```sh
claude mcp list
```

```powershell
Get-Content ~/.claude.json | Select-String 'mcpServers|nmem'
Get-Content ~/.claude/settings.json | Select-String 'nmem'
```

**Codex:**

```sh
codex mcp list
```

```powershell
Get-Content ~/.codex/config.toml | Select-String 'nmem|mcp_servers'
```

Anything reporting `nmem-mcp` or `nmem-hook-*` is on the old store.

## 1. Move the MCP server

Remove the old entry, then add b4a pointing at the same database the rest of
your setup uses:

**Claude Code**

```sh
claude mcp remove neural-memory
claude mcp add brain4agent -e BRAIN4AGENT_DB=/path/to/b4a.db \
  -- python -X utf8 -m brain4agent.mcp_server
```

**Codex**

```sh
codex mcp remove neural-memory
codex mcp add brain4agent --env BRAIN4AGENT_DB=/path/to/b4a.db \
  -- python -X utf8 -m brain4agent.mcp_server
```

Drop the environment variable to use the per-user default instead. What matters
is that **every** client and hook resolves to the *same file*. Two stores is the
bug, not the inconvenience.

Confirm with `claude mcp list` / `codex mcp list`: b4a should show connected.

## 2. Move the hooks

Hooks are where a stale client is quiet about being stale: a hook that consults
an empty or wrong store prints nothing, and "nothing matched" looks exactly like
"there was nothing".

**Claude Code** — edit `~/.claude/settings.json` (or the project's
`.claude/settings.json`). Remove the groups whose `command` starts with
`nmem-hook-`, keeping any other hooks, and merge in
`integrations/claude-code/hooks.json`:

```json
{"hooks": {"UserPromptSubmit": [{"hooks": [{
    "type": "command",
    "command": "python -X utf8 -m brain4agent recall-hook --format claude-code --top-k 3 --max-chars 1500",
    "timeout": 30
}]}]}}
```

`--format claude-code` is not optional here — see
`integrations/claude-code/README.md` for the contract difference.

**Codex** has no hook to move; it never had one. Step 1 is the whole migration.

## 3. Verify, do not assume

A hook that is wired to the wrong file and a hook with nothing to say both
produce empty output. Test it with a prompt you know has a memory:

```sh
# Claude Code pays this on every prompt; run it once by hand to see the block
echo '{"prompt": "<a question whose answer you know is stored>"}' \
  | python -X utf8 -m brain4agent recall-hook --format claude-code
```

A non-empty block means the wiring works. Empty means either no match or the
wrong database — check the path before concluding the memory is gone.

Then confirm in a live session: ask the client something from an earlier
session. `/hooks` in Claude Code shows what is registered.

On Windows, feed the payload via a file rather than a PowerShell string, or the
CJK characters are replaced with `?` before the hook sees them — the trap
`integrations/hooks/README.md` measures.

## What not to do

- **Do not run both.** A working nmem and a working b4a in the same client is
  still one wrong answer away from "not in memory" for something that is.
- **Do not delete `b4a-nmem.db`.** It is not a runtime dependency, but it is the
  data source for `bench/nmem/` and the rollback point.
- **Do not point a hook at one database and the MCP server at another.** That is
  the same failure with an extra step.
