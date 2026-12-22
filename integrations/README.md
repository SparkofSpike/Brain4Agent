# Integrations

Ways to connect Brain4Agent to an agent runtime. All of them reuse the same
library; none of them adds a dependency to the core.

## MCP server

The default integration. Any MCP client can load it:

```json
{"mcpServers": {"brain4agent": {
    "command": "python",
    "args": ["-m", "brain4agent.mcp_server"],
    "env": {"BRAIN4AGENT_DB": "/path/to/brain.db"}
}}}
```

Thirteen tools: `b4a_remember`, `b4a_supersede`, `b4a_unsupersede`, `b4a_recall`,
`b4a_ask`, `b4a_session`, `b4a_stats`, `b4a_reinforce`, `b4a_forget_decayed`,
`b4a_duplicates`, `b4a_grave`, `b4a_restore`, `b4a_compact`. The `b4a_` prefix
keeps them from colliding with another memory server in the same client.

Two of them delete memories and neither does so by default:
`b4a_forget_decayed` is a dry run unless `apply: true`, and it refuses to
remove more than half the store in one call (D-055, D-056). Every delete is
archived first, so `b4a_grave` shows what went and `b4a_restore` puts it back --
forgetting releases the index rather than destroying the only copy.

`b4a_stats` and `b4a_recall` return a `compaction` key when free pages are worth
reclaiming. Nothing runs automatically (D-064).

Requires `pip install -e ".[precise]"` (or `pip install Brain4Agent[precise]`
once published).

## CodeWhale hook

CodeWhale calls a hook before the prompt reaches the model, and the hook can
replace that prompt. That closes the gap MCP structurally cannot: a server is
pull-only, so it can never volunteer a memory the agent did not think to ask
for.

```sh
# copy the [[hooks.hooks]] entry into ~/.codewhale/config.toml
cat integrations/codewhale/hooks.toml
```

The command is `python -X utf8 -m brain4agent recall-hook`. It reads the
submission as JSON on stdin and prints `{"text": "<memory block>\n\n<original>"}`
when something matches. When nothing matches it prints nothing and the prompt
is untouched — the same contract as `recall-context`, expressed in JSON.

This is the path to use **on Windows**. CodeWhale spawns the hook with `cmd /C`
and speaks JSON over a pipe, so the prompt never passes through a console code
page. The `?`-for-CJK corruption documented in `hooks/README.md` cannot occur.

| | `recall-context` | `recall-hook` |
|---|---|---|
| stdin | plain text | JSON (`message_submit` payload) |
| stdout | text block | `{"text": ...}` JSON |
| no match | empty stdout | empty stdout |
| bad input | empty stdout, exit 0 | empty stdout, exit 0 |

Both share one retrieval and shaping function, so the excerpts are identical.
Only the wire format differs.

## CodeWhale plugin

A plugin bundle is the hook above plus the skill below, delivered as one
installable unit instead of two edits you make by hand. Everything under
`integrations/codewhale/brain4agent/` is that bundle:

```
plugin.json              # name, version, author, and what it contributes
hooks/b4a-recall.toml    # the message_submit hook
skills/brain4agent/      # a byte-identical copy of the skill
```

Install it with the client's own command, which copies the directory into
`~/.codewhale/plugins/brain4agent/`:

```sh
/plugin install ./integrations/codewhale/brain4agent
```

Dropping the directory there by hand works too, followed by `/plugin reload`.
Either way a newly installed bundle arrives **disabled and untrusted**, and both
have to be cleared before the hook fires:

```sh
/plugin validate brain4agent   # schema and component check, changes nothing
/plugin enable brain4agent     # first run opens the review screen
/plugin trust brain4agent <content-sha256>.<capability-sha256>
/plugin enable brain4agent     # now it contributes hooks and skills
```

The review screen prints the exact `trust` command, including both full
digests. Copy that line rather than the shortened form shown in the listing —
the token is the pair of full SHA-256 receipts of what you just reviewed. Trust
does not enable and enable does not trust; the two flags are separate, and
`/plugin disable` keeps trust while `/plugin revoke` keeps the enable bit but
stops the bundle until it is reviewed again.

**The one step the plugin cannot do for itself.** `BRAIN4AGENT_DB` has to be
set in the environment CodeWhale was started from:

```powershell
$env:BRAIN4AGENT_DB = '/path/to/brain.db'   # absolute; on Windows that means a
                                           # drive-letter path
codewhale
```

The database path cannot live in the bundle. A plugin hook runs in the active
workspace and may not set `working_dir`, so a relative path would mean one
database per workspace; and plugin validation rejects absolute paths in
arguments. Without the variable the CLI falls back to `./brain.db`, which is
rarely what you want. `tests/test_plugin_bundle.py` locks both restrictions so
a future edit cannot quietly reintroduce them.

**Why there is no `mcp.json` here.** A plugin-contributed stdio server inherits
only CodeWhale's scrubbed base environment, plus explicitly reviewed
`${SOURCE_ENV}` mappings — the user's own MCP config gets a wider environment
than a plugin does. Shipping a server in this bundle would therefore need the
database path passed as an argument, which plugin validation refuses. The MCP
server stays a thing you configure yourself; see above.

Publishing a second, plugin-owned memory server is also the failure D-031
records: two memory servers in one client, and the agent queries the wrong one
and reports "not in memory" for something that was in the other. One store, one
server, configured by hand, is the arrangement that has been tested.

## CodeWhale / Claude Code skill

A skill carries no protocol — it is a document the agent reads and then calls the
CLI. Useful when changing `mcp.json` and restarting the client is not worth it,
or when the agent should decide *when* to consult memory rather than having the
tools always present.

```sh
# personal skills
cp -r integrations/skills/brain4agent ~/.agents/skills/

# or project-scoped
cp -r integrations/skills/brain4agent .agents/skills/
```

The skill assumes `brain4agent` is importable. Install it first:

```sh
pip install -e ".[precise]"
```

Both paths are the same underlying code, so a fix in `src/` reaches both.

## Which one to use

| | MCP | skill | hook |
|---|---|---|---|
| Setup | edit config, restart client | copy a directory | edit config, restart client |
| Invocation | tool call, always available | agent reads and decides | automatic, before each prompt |
| Token cost | tool schemas always in context | skill body only when loaded | only when something matches |
| Best for | frequent use in one client | occasional use, many clients | context you did not know to ask for |

The plugin bundle is not a fourth option in that table — it ships the hook and
the skill together for clients that support plugins. Use it when you want the
hook without hand-editing config; use the MCP server alongside it either way,
since the hook can only inject and never records anything.
