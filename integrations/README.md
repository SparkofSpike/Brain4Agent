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

