# DeepSeek Harness (DSH)

The first host where Brain4Agent has a **published entry**, because DSH's market
is decentralised: there is no reviewer. You publish an index, and whoever adds it
sees what it lists.

Two artifacts live here:

```
bundle/          the profile bundle -- package.json + a patch, no TypeScript
index/index.json the market index that lists it
```

## What the bundle is

A `package.json` with a `dsh.bundle.patch` key, an empty `index.js`, and
`cordis.patch.yml`. That patch inserts one row:

```yaml
- id: brain4agent-mcp
  name: '@deepseek-ai/dsh-mcp-client'
  config:
    serverName: brain4agent
    transport: stdio
    command: python
    args: [-X, utf8, -m, brain4agent.mcp_server]
```

The entry module is literally `export {};` -- DSH's own market bundle is the
same shape. There is no logic because there is nothing for it to do:
`dsh-mcp-client` starts the Python MCP server (already on PyPI) over stdio, and
the harness registers its tools as native ones. Retrieval stays in Python, where
the benchmarks are. Porting it to TypeScript would be a second implementation
with no measurement behind it (D-080).

Tools appear namespaced: `brain4agent_b4a_recall`, `brain4agent_b4a_remember`,
and the other eleven.

## Install

```sh
pnpm add -g pnpm          # dsh plugin shells out to pnpm
dsh plugin --profile web install brain4agent-dsh
```

The package has to be resolvable -- from npm, or from a checkout with
`"brain4agent-dsh": "file:/path/to/integrations/dsh/bundle"` in the profile's
`package.json`. `dsh plugin install` alone does not create that entry; DSH's
market Discover tab does, or you add it yourself.

Verify the patch applied:

```sh
dsh --profile web --dump-config | grep -A8 brain4agent-dsh
```

You want a `# == brain4agent-dsh` section and **no** `skipping profile bundle`
line. A skip means the package did not resolve, and the tools silently would
not exist.

## Requirements

- DSH **0.4.0-rc.2 or later**. 0.2 had no market and no `dsh-experimental-*`
  packages; the index format is new in 0.4.
- Node **^24.22.3 || >=26.13.1** -- DSH 0.4's own requirement, not ours.
- `pip install Brain4Agent` (or an editable install), because the patch runs
  `python -m brain4agent.mcp_server`.

## The store

`BRAIN4AGENT_DB` is optional in the patch: without it the CLI falls back to the
per-user data directory, which is absolute and therefore the same file from every
project. Set it in the environment to share one store with another client.

**Do not hard-code a path into the patch.** A pinned path is one machine's, and
a second store inside one harness is the failure D-031 records: the agent asks
one server, is told "no such memory", and the memory was in the other.

If a hand-written `mcp-b4a` row already exists in `$DSH_HOME/cordis.patch.yml`,
remove it. Two rows pointing at the same server offer every tool twice under two
namespaces, which is the same ambiguity one layer down.

## Publishing the index

`index/index.json` is format 1. Serve it over HTTPS, or point DSH at the raw
file in this repository:

```sh
git+https://github.com/SparkofSpike/Brain4Agent?path=integrations%2Fdsh%2Findex%2Findex.json
```

Then add it in DSH's Plugins page (Settings → plugin index sources) or through
`plugin_market`. The entry appears in Discover and installs with one click.

Two rules the validator enforces, both easy to trip:

- `metadata.categories` must declare an id **before** a plugin references it.
- The entry `name` must equal the bundle's `package.json` name, and the listed
  `version` must equal its `version`. Otherwise the install id and the loaded
  package disagree.

`tests/test_dsh_bundle.py` runs the shipped index through DSH's own
`parseMarketIndex` and `marketInstallTarget`, so a format change fails in CI
rather than in someone's Discover tab.
