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

Install it from the public repository -- no checkout, no build, nothing to
clone. The client fetches the archive, finds the one `plugin.json` inside it, and
copies that bundle to `~/.codewhale/plugins/brain4agent/`:

```sh
codewhale plugins install github:SparkofSpike/Brain4Agent
```

That is the whole download step. The spec forms the client accepts are
`github:owner/repo`, `git:github.com/owner/repo@tag`, `npm:package@1.2.3`, and a
plain archive URL with an optional `#path=<bundle-dir>` fragment selecting which
directory to install. `github:` works here because the repository contains
exactly one `plugin.json`; an archive with two or more is refused as a mono-repo,
which is why the bundle lives at a fixed path and nothing else declares one.

Pin a released tag when you want a reproducible install:

```sh
codewhale plugins install "git:github.com/SparkofSpike/Brain4Agent@v0.5.0"
```

That is the first tag containing this bundle. `v0.4.0` predates the plugin
directory entirely, so pinning it installs nothing usable -- which is why
`v0.5.0` is the oldest tag the docs name.

A newly installed bundle arrives **disabled and untrusted**, and both have to be
cleared before the hook fires:

```sh
codewhale plugins trust brain4agent    # shows the capability review, then asks
codewhale plugins enable brain4agent
```

In a session the same three steps are `/plugin validate`, `/plugin trust` and
`/plugin enable`. Trust does not enable and enable does not trust; the two flags
are separate, and `/plugin disable` keeps trust while `/plugin revoke` keeps the
enable bit but stops the bundle until it is reviewed again.

**The trust step is deliberately the person's.** `codewhale plugins trust`
refuses an approval issued by an agent -- *"The agent may approve only a plugin
it installed with `codewhale install` from a folder inside its project"* -- and
`CODEWHALE_AGENT_PROJECT` is how it knows. An agent can run the install; it
cannot grant the authority. That is the design, not a limitation to work around.

**Which hook form, and why there are two.** The shipped command is
`python -X utf8 -m brain4agent recall-hook`, which assumes `pip install
Brain4Agent` has been run. Measured at 2902 ms per prompt.

The bundle also documents a self-contained form built on `uvx`, which needs no
Python installation at all -- it fetches and caches the package on first use,
the same arrangement as `npx -y`:

```
command = "uvx --from git+https://github.com/SparkofSpike/Brain4Agent@<commit> brain4agent recall-hook ..."
timeout_secs = 120
```

It is not the default because it measured worse in the two ways that matter for
a hook that runs on every prompt: 4458-5179 ms warm against 2902 ms, and 18847 ms
when GitHub is unreachable, which very nearly exhausts the 20 s timeout the
Python form uses. If you take the `uvx` form, raise `timeout_secs` as shown and
pin a tag -- an unpinned `git+` source makes `uvx` re-resolve HEAD on every run.

**Where the database lives.** `BRAIN4AGENT_DB` still overrides everything, but
it is no longer required. Without it the CLI falls back to a per-user data
directory -- `%LOCALAPPDATA%\brain4agent\brain.db` on Windows,
`~/Library/Application Support/brain4agent/brain.db` on macOS,
`$XDG_DATA_HOME/brain4agent/brain.db` on Linux -- which is absolute, so a plugin
hook finds it no matter which workspace happens to be active.

That default used to be `./brain.db`. A plugin hook runs in the active workspace
and may not set `working_dir`, so the old default meant one database per project,
each looking correctly installed and empty. The hook is silent when nothing
matches, so a wrong file and an empty memory were indistinguishable from the
outside.

If you already have memories at the old location, copy them forward with:

```sh
brain4agent relocate-db --from <old path> --apply
```

It uses SQLite's backup API rather than a file copy (commits still sitting in the
`-wal` sibling would otherwise be lost with no error), verifies the row count,
and never deletes or modifies the source.

**Pinning it explicitly, when you want to.** `--db` is a *global* argument on
Brain4Agent's root parser, so `brain4agent --db <path> recall-hook` is valid, and
`tools/install-codewhale-plugin.ps1` bakes a chosen path into the bundle's hook
command before installing:

```powershell
powershell -ExecutionPolicy Bypass -File tools\install-codewhale-plugin.ps1
```

With no `-DbPath` it reuses the path already configured for the `b4a` MCP server
in `~/.codewhale/mcp.json`. That matters beyond convenience: two stores is the
D-031 failure, where an agent asks one server, is told "no such memory", and the
memory was in the other. It installs, verifies the generated TOML parses, runs the
hook through `cmd /C` the way CodeWhale will, and reports whether anything was
injected.

A plugin hook still may not set `working_dir`, and it runs in the active
workspace, so a *relative* path in the hook command would mean one database per
workspace. `tests/test_plugin_bundle.py` keeps the shipped bundle free of one, and
`tests/test_paths.py` keeps the fallback absolute.

**The trust step is yours, not an agent's.** Run the installer in your own
terminal. CodeWhale marks every process an agent starts with
`CODEWHALE_AGENT_PROJECT`, and `plugins trust` refuses an agent-issued approval:
*"The agent may approve only a plugin it installed with `codewhale install` from
a folder inside its project"*. A script run from an agent session will install
fine and then print the two commands for you to run yourself.

**Why a pinned path is written as a TOML literal string.** A basic (double-quoted)
TOML string treats a backslash as an escape, so a Windows path cannot be written
there: a segment like `\temp` is read as a tab followed by `emp`, and a segment
starting with a backslash-letter pair TOML does not recognise fails to parse
outright. Neither failure is caught at install time -- `plugins install` does not
parse the hooks file at all, which a negative control showed by installing a
bundle whose hooks file sets the explicitly rejected `working_dir`. The rejection
only fires when hooks load. The installer therefore validates the generated TOML
itself with `tomllib`, and emits the command inside single quotes, where a
backslash is just a backslash.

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

## Claude Code

Two routes, both documented in `claude-code/`: the MCP server (pull) and a
`UserPromptSubmit` hook (push). The hook is where the contract differs from
CodeWhale's -- see below.

```sh
claude mcp add brain4agent -e BRAIN4AGENT_DB=/path/to/brain.db \
  -- python -X utf8 -m brain4agent.mcp_server
```

```json
{"hooks": {"UserPromptSubmit": [{"hooks": [{
    "type": "command",
    "command": "python -X utf8 -m brain4agent recall-hook --format claude-code",
    "timeout": 30
}]}]}}
```

`--format claude-code` is required, and the reason is a contract difference, not
a preference:

| | CodeWhale `message_submit` | Claude Code `UserPromptSubmit` |
|---|---|---|
| stdin field | `text` | `prompt` |
| stdout | `{"text": ...}` | plain text, appended as context |
| replaces the prompt | yes | **no** |
| exit 2 | ignored | **blocks the prompt** |

Claude Code has no replacement mechanism, so the CodeWhale form's JSON envelope
would be appended verbatim as a JSON literal. It also reserves exit 2 for "reject
this prompt", which is why `recall-hook` returns 0 on every path -- unreadable
input, wrong payload shape, missing database -- and declines by printing nothing.
`tests/test_recall_hook_claude_code.py` asserts that per path.

## Codex CLI

MCP only. `codex mcp add brain4agent --env BRAIN4AGENT_DB=... -- python -X utf8 -m
brain4agent.mcp_server`, or by hand in `~/.codex/config.toml`; see `codex/`.

**There is no hook.** Codex exposes no event that can extend a prompt before the
model reads it -- its `notify` key is a turn-*ended* callback and cannot
influence the prompt. So on Codex, memory is available when the agent asks for
it, and proactive recall is a Claude Code or CodeWhale feature. That is a client
capability boundary; `codex/README.md` states it rather than implying more.

## DeepSeek Harness (DSH)

The only host with a published entry, because DSH's market is decentralised --
there is no reviewer. `dsh/` holds a profile bundle and the index that lists it.

```sh
dsh plugin --profile web install brain4agent-dsh
```

The bundle carries no JavaScript: it is a `package.json` with a
`dsh.bundle.patch` key, an empty `index.js`, and a patch that inserts one
`dsh-mcp-client` row running `python -m brain4agent.mcp_server`. Tools arrive as
`brain4agent_b4a_recall` and so on. Porting the core to TypeScript would be a
second implementation with no benchmark behind it (D-080).

Requires DSH >= 0.4.0-rc.2 (0.2 had no market) and Node ^24.22.3 || >=26.13.1
(DSH's own floor). See `dsh/README.md` for the index and the two validator rules
that are easy to trip.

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
| CodeWhale | yes | yes | yes (`message_submit`) |
| Claude Code | yes | yes | yes (`UserPromptSubmit`, `--format claude-code`) |
| Codex | yes | yes | **no hook exists** |
| DSH | yes, as a bundle | yes | via the `dsh-hooks-claude-code` bridge |

The plugin bundle is not a fourth option in that table — it ships the hook and
the skill together for clients that support plugins. Use it when you want the
hook without hand-editing config; use the MCP server alongside it either way,
since the hook can only inject and never records anything.
