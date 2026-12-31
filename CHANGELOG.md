# Changelog

All notable changes to this project are documented in this file. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the
project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- A DeepSeek Harness bundle and market index (D-080). `integrations/dsh/` holds
  a profile bundle -- `package.json` with `dsh.bundle.patch`, an empty
  `index.js`, and a `cordis.patch.yml` that inserts one `dsh-mcp-client` row
  running `python -m brain4agent.mcp_server` -- and a format-1 market index that
  lists it. There is no JavaScript in the bundle because there is nothing for it
  to do: the stdio boundary is the whole point, and the retrieval core stays in
  Python.

  DSH is the first host where a Brain4Agent entry can exist at all. Its market
  is decentralised: you publish an index, a user adds its URL, and no reviewer
  stands between. Claude Code's directory refuses hooks and local MCP servers
  from unverified organizations (D-079); DSH has no such gate.

  Verified end to end, not described: `pnpm` installs the bundle into a profile,
  DSH reads `dsh.bundle.patch` and applies it, and `--dump-config` shows the
  `brain4agent-mcp` row with zero `skipping profile bundle` warnings. The index
  parses through DSH's own `parseMarketIndex` and resolves to
  `brain4agent-dsh@0.5.0`.

### Added

- Claude Code support, both routes (D-077). The MCP server already worked --
  it is a standard stdio server -- so this adds the missing half: a
  `UserPromptSubmit` hook. `recall-hook` gains `--format claude-code`, which
  reads the prompt under `prompt` instead of `text` and prints plain text for
  the client to append, because Claude Code has no prompt-replacement
  mechanism. The default stays `codewhale`, so the existing contract is
  unchanged; `tests/test_recall_hook_claude_code.py` pins both, including that a
  CodeWhale payload injects nothing through the Claude Code hook.

  Every path exits 0. Claude Code reserves exit 2 for "block this prompt", so a
  hook that crashed that way would cost the user their message; the tests assert
  exit 0 for unreadable input, wrong payload shape and a missing database.

- `integrations/claude-code/` and `integrations/codex/` (D-077). Codex gets MCP
  and the skill; it gets no hook because the client has none -- its `notify` key
  fires after a turn and cannot touch the prompt. The docs say that plainly
  instead of implying parity.

### Changed

- Query latency, with no score moved (D-072). `BM25._apply_proximity` now asks
  each candidate's term multiset whether it holds zero, one or several of the
  query's ASCII terms before scanning any token: zero keeps the score, one
  applies the single-term proximity without the scan, and only two or more
  reach `window_proximity`. On the LoCoMo run 42% of the calls held no query
  term and another 37% held exactly one -- 80% of the time spent in the scan --
  and `_apply_proximity` fell from 23.6 s to 7.1 s across 1540 queries.
  `evidence.build_evidence` counts `term_frequencies` first and, on the undated
  path, reads `corpus_missing` and `corpus_terms` out of those counts instead
  of joining the whole store into one string and walking every session twice
  more; the dated path (`as_of`, `known_as_of`) keeps its join because the era
  and the corpus are different inputs there. Together the LoCoMo query phase
  went from 45.4 s to 21.7 s (29.5 to 14.1 ms/query) and a 3000-row synthetic
  store from 9.30 to 8.41 ms/query, with every benchmark number unchanged.

- A disabled proximity window no longer moves a one-term document's score
  (D-073): the presence shortcut is gated on `proximity_window >= 1`, matching
  `window_proximity`'s own guard. Default reads were never affected.

- Filtered reads rank only what they can return (D-074). `BM25.search` takes an
  optional `candidate_filter`, and `MemoryStore.search` passes the visibility
  rules it used to apply after ranking, so a tag-, kind-, writer-, date- or
  supersession-excluded memory pays no BM25 score and no proximity scan. On
  LoCoMo `window_proximity` calls fell 72,369 -> 21,202.

- Query word counts are memoised per store view (D-075). The undated
  `build_evidence` path reads `term_frequencies` from `MemoryStore._term_df`,
  dropped by `_reload` and `add` and capped at 4,096 terms; the dated path never
  uses it. On LoCoMo `build_evidence` fell from 11.92 s to 3.67 s over 1540
  queries and, with the candidate filter, the query phase from 25.76 s to
  9.80 s (16.72 to 6.37 ms/query). All three benchmark gates are unchanged.

- Proximity re-ranking reuses each document's query-term positions from its
  second scan on (D-076). The table is built lazily, capped at 500,000 cached
  tokens, and dropped on rebuild or replacement; documents scanned once never
  allocate one. On LoCoMo the query phase went from 46.20 s on baseline to
  7.39 s (30.00 -> 4.80 ms/query), with `window_proximity` down from 270,409
  calls to 272 (the first scan of each of the 272 sessions). Scores and all
  three benchmark gates are unchanged.

## [0.5.0] - 2026-12-23

### Added

- CodeWhale plugin bundle (`integrations/codewhale/brain4agent/`): the recall
  hook and the memory skill delivered as one installable unit --
  `codewhale plugins install github:SparkofSpike/Brain4Agent`, then
  `plugins trust` and `plugins enable`, because a fresh bundle arrives disabled
  *and* untrusted. Installed from a public source rather than a local directory:
  a setup step that starts with a repository checkout is not an install. The
  client fetches the archive and picks the bundle out of it, which works because
  the tree contains exactly one `plugin.json` (D-069). The shipped command is the
  local `python -m brain4agent recall-hook` form at 2902 ms per prompt; the
  self-contained `uvx` form stays in both hooks files as a commented fallback
  with its own 120 s timeout, because it measured 4458-5179 ms warm and 18847 ms
  when GitHub is unreachable, against a 20 s hook budget. The shipped bundle
  carries no database path: a plugin hook cannot set `BRAIN4AGENT_DB` for itself
  (`struct Hook` has no `env` field) and may not set `working_dir`, so a path in
  the bundle would be one machine's path, and a relative one would mean one
  database per workspace. No `mcp.json`: a plugin-contributed stdio server
  inherits only the scrubbed base environment, and a second memory server
  alongside the hand-configured one is the D-031 misjudgement.
  `tests/test_plugin_bundle.py` locks the closed manifest schema, the hook
  restrictions, that the bundled skill is byte-identical to
  `integrations/skills/brain4agent/SKILL.md`, and that the active hook never
  fetches (D-067).

- `tools/install-codewhale-plugin.ps1`: install the plugin and pin its database
  in one command. It copies the bundle, writes `--db <absolute path>` into the
  copy's hook command, installs that copy, validates the generated TOML, and runs
  the hook through `cmd /C` to report whether anything was injected. With no
  `-DbPath` it reuses the path already configured for the `b4a` MCP server in
  `~/.codewhale/mcp.json`, so both read one store. This corrects D-067: an
  absolute path in a *hook* argument is not rejected -- that rule governs
  `mcp_servers` argv -- and `--db` is a global argument, so `brain4agent --db
  <path> recall-hook` is valid. The path goes into a TOML *literal* string,
  because a basic one turns `\t` in a path segment into a tab. Trust is left to
  the person: `plugins trust` refuses an agent-issued approval, so a script run
  from an agent session installs and then prints the two commands to run by hand
  (D-068).

- CodeWhale `message_submit` hook: `recall-hook` reads the submission as JSON
  on stdin and prints `{"text": "<memory block>\n\n<original prompt>"}` when
  something matches, so memory that the agent never thought to ask for arrives
  before the model sees the prompt. It shares one retrieval path with
  `recall-context` -- same excerpts, different wire format -- and stays silent
  on every failure (invalid JSON, missing database, nothing relevant), which
  leaves the prompt exactly as typed. Oversized replacements are dropped rather
  than truncated, so a long prompt never loses the user's words. Runs under
  `cmd /C`, so the PowerShell CJK corruption documented in
  `integrations/hooks/README.md` cannot occur (D-066). Config sample in
  `integrations/codewhale/hooks.toml`.

- Memories now record who wrote them: a `writer` column holding the calling
  agent's own name (`SpikeBot 000(CodeWhale-LOCAL)`, `SpikeBot
  007(OpenDesign-LOCAL)`, ...). `b4a_remember` accepts `writer` and its schema
  tells the model to default it to its own name; the MCP server falls back to
  `BRAIN4AGENT_WRITER` when the caller omits it (empty by default). The CLI
  gets `--writer` on `add`, `remember` and `exchange`. `b4a_recall` evidence
  rows, `b4a_session` turns and `b4a_grave` rows report it back (D-065).

- Filter and count by writer: `search(writers=[...])` keeps only memories
  written by the named agents (exact match; unnamed memories never match a
  named one), exposed as `writers` on `b4a_recall` and as repeatable
  `--writer` on CLI `search` and `recall-context`. `store.writer_counts()`
  returns live memories per writer; `b4a_stats` and CLI `stats` print a
  `writers:` breakdown with unnamed rows as `(unnamed)`, and CLI `search`
  shows `writer=...` on evidence headers.

- The writer is a plain column, not a tag: agent names contain a space, and
  tags forbid spaces. The `graveyard` table mirrors the column so delete and
  restore keep it, and existing databases gain it through the normal
  `_migrate` path with an empty value -- no guessed provenance.

### Changed

- **The default database is no longer `./brain.db`.** With no `--db` and no
  `BRAIN4AGENT_DB`, the store now goes to the per-user data directory:
  `%LOCALAPPDATA%\brain4agent\brain.db` on Windows (not `APPDATA`, which a
  roaming profile copies between machines, WAL sibling included), `~/Library/
  Application Support/brain4agent/brain.db` on macOS, and `$XDG_DATA_HOME/
  brain4agent/brain.db` (falling back to `~/.local/share`) elsewhere. The
  precedence order is unchanged; only the last resort moved, and it is now
  absolute.

  The relative default was wrong for how this tool is used rather than merely
  inconvenient. An MCP server is spawned by a client with no promise about its
  working directory, and a CodeWhale plugin hook runs in the active workspace --
  where a plugin may not set `working_dir`. Every project therefore got its own
  database, each one looking correctly installed and empty, and the hook's
  designed silence made "wrong file" indistinguishable from "nothing relevant".

  `brain4agent.paths` is now the single definition, imported by both `cli.py` and
  `mcp_server.py`; previously each carried its own copy, which is how a CLI ends
  up writing where the server does not read. `MemoryStore`'s own `"brain.db"`
  parameter default is deliberately unchanged: a library may not guess where a
  caller's data belongs.

- `relocate-db` copies a database left at the old relative location to the
  platform default. It is never automatic -- silently moving a file on someone
  else's disk is not a decision a default may make. Dry run by default; `--apply`
  copies; a target that already holds memories is refused unless `--force`, which
  keeps the replaced file as `.replaced`. The copy uses SQLite's backup API, not
  `shutil.copy2`: commits still only in the `-wal` sibling would otherwise be
  lost without an error. The source is never modified or deleted.

## [0.4.0] - 2026-12-20

### Added

- `stats` and `recall` return a `compaction` key when the store is carrying
  enough free pages to be worth rewriting: at least 30% free and at least
  256 KB. The CLI `stats` prints the same sentence. Nothing runs automatically
  -- the hint is evidence and the call is the caller's (D-064).

- The signal is SQLite's freelist, not the WAL. Measured on a store that never
  deleted a row: it reaches 4,132,392 bytes of WAL from ordinary writes because
  `wal_autocheckpoint` (1000 pages) bounds it there, while `freelist_count` stays
  0. A WAL-based hint would fire on every healthy store; after pruning 3000 rows
  to 50 the freelist held 853 of 1072 pages (79.6%, 3.49 MB), which is the space
  `compact` actually returns.

- `compact` (CLI) and `b4a_compact` (MCP) return disk space left behind by
  deletions. Deleting rows never shrinks the SQLite file, and in WAL mode the
  deletes accumulate in the log -- a pruned store can be *larger* than before it
  was pruned. Measured: 300 rows pruned to 5 left 4,415,040 bytes on disk, of
  which 4,128,272 were `-wal`; `VACUUM` alone changed the total by zero.

- The two statements together took that store to 401,408 bytes, a 90.9%
  reduction, and `restore` still worked afterwards. `VACUUM` then
  `wal_checkpoint(TRUNCATE)`, in that order -- checkpointing first left 1,042,576
  bytes behind because VACUUM writes to the log too. Refuses inside a
  transaction rather than committing a pending write to proceed.

### Fixed

- `stats` (CLI and `b4a_stats`) reports how many memories are archived, printed
  only when non-zero. A store that counted live rows alone read as empty after a
  prune while the tombstones were still on disk (D-061).

- The graveyard is capped at 1000 tombstones and expires the oldest first. Both
  size-derived ceilings failed a measurement: a cap on the current live count
  collapses exactly when the archive fills, and a cap on the historical maximum
  grows with the archive it is meant to bound (D-061).

- `grave` reported the *oldest* deletion in a batch as the newest. One prune
  stamps every tombstone with the same second, so ordering fell back to a
  sequence column that was written in the caller's session order -- which `prune`
  builds newest-first. Tombstones are now inserted in the source table's write
  order, and `seq` is an AUTOINCREMENT key so a deleted-and-rearchived row always
  sorts last (D-061).

- The tool-list check only read the English README, so `README.zh-CN.md`,
  `README.ja.md` and `README.ko.md` still listed ten tools after `b4a_grave`
  and `b4a_restore` shipped in 0.3.0. The check now discovers every
  `README*.md` and fails if one is uncovered (D-062).

- Tests read CLI output as UTF-8 explicitly. `subprocess.run(..., text=True)`
  without `encoding` decoded with the platform locale, which is cp1252 on the
  Windows CI runner, so Chinese output failed there while passing locally; a
  source check now rejects any text-mode subprocess call that omits the codec.

## [0.3.0] - 2026-12-06

### Fixed

- **The commit guard's allowlist exempted whole files.** `ALLOW` promised
  line-level matching and implemented `if path in ALLOW: return []`, so
  `.gitignore` and four others were never scanned at all. Exemptions are now
  (path, rule, exact line), `--scan-tracked` runs in CI rather than only at
  release time, and the path-resolution bug that made every exemption dead on
  `--scan-dir` is fixed (D-058).

- **The proactive-recall hook never read a prompt.** It used
  `[Console]::In.ReadToEnd()`, which is empty under the `powershell -File`
  invocation its own README shows, so it exited 0 with no output on every
  prompt -- indistinguishable from a correct "nothing relevant". It reads the
  raw stdin stream now, and the README tells the caller to set
  `$OutputEncoding` first, because PowerShell replaces CJK with `?` before the
  script runs (D-059).

- `integrations/README.md` listed seven MCP tools when the server had ten;
  a test now asserts every tool-listing document against the server's own
  schema table.

### Added

- `grave` (CLI) and `b4a_grave` (MCP) list what has been deleted, newest first,
  with the reason and timestamp. `restore` (CLI) and `b4a_restore` (MCP) put it
  back by session or memory id, keeping the original id, weight, access count
  and tags (D-060).

- **Every delete path is now reversible.** `prune`, `prune_by_weight` and
  `forget_session` copy the row into a `graveyard` table inside the same
  transaction as the delete, so a crash cannot land between them and no delete
  can take something the store cannot name afterwards. Forgetting still frees the
  in-memory index, which was the point; it no longer destroys the only copy.

- `decay` and `prune-by-weight` (CLI) and `b4a_forget_decayed` / `b4a_reinforce`
  (MCP) put weight-based forgetting on the product surface for the first time.
  Deletion is a dry run without `--apply`, `decay` skips memories a search
  returned, and the prune refuses to remove over half the store in one call
  (D-056).
- `reinforce` also runs on the retrieval path when `BRAIN4AGENT_REINFORCE=1`,
  so weight can follow what was actually used. Off by default: the published
  benchmark numbers were all measured with it off.

- `duplicates` (CLI) and `b4a_duplicates` (MCP) report groups of memories saying
  the same thing, with a count and a session count per group. They report and
  never merge -- the store-wide counterpart of `duplicates_of`, which stays
  library-only. On the live store 1013 of 2999 memories (33.8%) fall into 45
  groups, the largest holding 140 copies (D-057).

## [0.2.0] - 2026-11-23

Second minor release. Twelve decision-log entries ship here (D-043 to D-054):
the storage probe that made the write path's cost visible for the first time,
bitemporal windows with `as_of`, and the index work that took the rebuild after
a write from 408.1 ms to 16.3 ms.

### Added

- `b4a_supersede` exposes explicit memory corrections through MCP. Remember,
  recall and session responses expose memory IDs; session history records the
  replacement link. Supersession rejects cycles before changing either memory.
- `b4a_unsupersede` takes a replacement link back, making the old memory current
  again. It restores retrieval; the vocabulary the replacement inherited is a
  one-way merge and stays.
- A replacement inherits the old memory's tags, so a scope-filtered query still
  reaches the correction instead of losing it (D-045).
- Recall rows carry `score_source`: the memory the score was computed against,
  when it differs from the row the result resolved to. Empty on an ordinary hit.
- Facts are bitemporal. `add(...)` and `remember(...)` take `valid_from` (when
  the fact was true) and `known_from` (when this store started believing it);
  `search(...)` takes `as_of`, `known_as_of`, or both, and both means the answer
  must have been true *and* believed at that instant. Every window is half-open.
  Through MCP: `b4a_remember` takes `valid_from` / `known_from`, `b4a_supersede`
  takes `valid_to` / `known_to`, and `b4a_recall` takes `as_of` / `known_as_of`;
  recall rows report all four timestamps so a backdated row cannot pass for one
  that was always known (D-047, D-054).
- `supersede` closes the validity window at the replacement's `valid_from` and
  the transaction window at the replacement's `known_from`, because hearing
  about a change is a separate event from the change. `--known-to` overrides it,
  and `unsupersede` reopens both.
- An empty dated result names the cause it actually had — absent from the whole
  corpus, not true in that era, or not believed yet — instead of reusing one
  sentence for all three (D-054).
- `bench/storage/probe.py` measures what the storage layer costs and where it
  stops being free: resident memory per index token, query latency by query
  shape, and the full index rebuild that follows a local write. The last one was
  invisible to every read-only benchmark, and it is the largest number in the
  set: 402 ms at 2,925 memories against 4 ms for a warm keyword query (D-043).

### Changed

- The index extends on a write instead of dirtying itself. A write used to make
  the next search re-read the whole corpus: 408.1 ms at 2,930 rows, 299.2 ms of
  it re-counting document frequencies over 25,715 terms that were already
  counted. Per-document structures are appended; the corpus-wide idf table has
  no subset to update, so it is still recomputed in full but deferred behind a
  flag and paid once by the next query (9.9 ms). The first query after a write
  answers in 16.3 ms, and fifty writes inside a batch leave the follow-up query
  at 16.7 ms instead of 393.0 ms (D-049).
- Linking a correction no longer costs a rebuild per link. `supersede` opened
  with a freshness check and closed by dirtying the index, so fifty links caused
  forty-nine whole-corpus rebuilds -- a bulk correction was quadratic in the
  corpus size while a bulk import had always been linear. The link now patches
  the in-memory row and defers the rebuild to the next read: 99 links on a
  2,000-row store go from 8.90 s to 0.015 s, and `supersede` itself stops
  tracking the corpus (5.81 / 28.49 / 91.22 ms at 200 / 1,000 / 3,000 rows,
  now 0.20 / 0.23 / 0.25 ms) (D-046).
- A correction patches one index entry instead of rebuilding. `BM25.set_document`
  rewrites the postings, document frequencies, phrase pairs and length of the
  one row whose vocabulary actually changed -- the replacement -- and
  `unsupersede` does not touch the index at all, because clearing
  `superseded_by` moves no tokens and visibility comes back from the chain walk
  in `search`. The first search after a correction goes from 368.8 ms to 2.4 ms,
  and after an undo from 375.9 ms to 2.2 ms; steady-state queries were already
  2.1-2.2 ms on the same store, so the peak is gone rather than deferred. The
  patch is allowed to decline -- an index with no per-document sequences cannot
  retract phrase entries, and an already-dirty index is missing rows no
  single-row patch can add back -- and the caller then falls back to a rebuild
  (D-050).
- `link()`, which adds the neighbour ids `expand_refs` follows, no longer dirties
  the index either. `refs` is not a ranking signal, so the index owed it
  nothing: 20 / 50 / 120 links cost 19 / 49 / 119 rebuilds, now zero, with the
  same 19 / 49 / 119 linked ids returned (D-051).
- `search` computes idf for the query's own terms instead of walking the whole
  vocabulary on every call: 2.08 ms to 0.01 ms per refresh on a 2,979-row copy
  (D-052).
- The fuzzy-correction table is built on first use rather than on every write.
  A write no longer pays for a table the next read may never ask for (D-053).

### Fixed

- A corrected row no longer reads stale through `session()`. `_reload` and
  `add` put the same `Memory` object in `_by_id` and `_by_session`, and five
  in-place rewrites (both halves of `supersede`, `unsupersede`, `reinforce`,
  `_refresh_weights`) then replaced it in `_by_id` only. Since `Memory` is
  frozen, a corrected row is necessarily a different object; and none of those
  paths set the dirty flag, because no row's tokens changed, so no rebuild was
  ever queued to repair the second map. The CLI showed it as `supersede`
  reporting the window closed and the next line printing "now ends at None".
  Both views are patched now, through one `_patch` (D-048).
- The transaction axis refuses a belief window that ends before it starts -- the
  guard the validity axis already had. Two `b4a_remember` calls carrying
  `valid_from` but no `known_from` default the belief to now, and an explicit
  earlier `known_to` inverted the window into one that answers no `known_as_of`
  at all, not even the instant the belief was actually held (D-054).

## [0.1.0] - 2026-11-12

First minor release. Six decision-log entries ship here (D-037 to D-042), all
retrieval, all measured, and three of them move a published benchmark.

### Added

- `SearchResult.term_frequencies` reports how many sessions each query term
  appears in. It is the evidence an agent needs when a two-word query returns a
  pile of same-topic memories: the word is too common, not missing and not
  misspelt (D-039).
- `SearchResult.related_terms` lists words the top sessions use that the query
  did not, and `b4a_recall` rows carry `tags`, `created_at` and `kind` from the
  turn that matched (D-040).
- `bench/real/probe.py` measures keyword-query retrieval against a real store
  without committing its contents.

### Changed

- `b4a_remember` writes `date:`, `kind:` and `project:` tags automatically.
  `project` comes from the argument or `BRAIN4AGENT_PROJECT`. The library's
  `add()` is unchanged; only the MCP tool adds the labels (D-040).
- Chinese retrieval: hit@1 0.9250 → 0.9500, hit@5 0.9750 → 1.0000, MRR
  0.9404 → 0.9613. Question words (哪个/为什么/哪里/什么) are dropped from the
  query side, and a session is scored from its best three turns instead of its
  best one (D-037).
- PrecisionMemBench: 34/43 active and 64/77 total → 42/43 and 72/77. The result
  set is sized from the names a query contains at any length, restricted to
  beliefs the case's scope can see; name matching is whole-word rather than
  substring; and an unknown English word is matched one edit away from a corpus
  word (D-038).
- LoCoMo: hit@1 0.6270 → 0.6310, MRR 0.7369 → 0.7402, from the same fuzzy path.
  LongMemEval is unchanged; its harness keeps bigrams, which measured better and
  8× faster than the store's tokenisers on the same tasks.
- English retrieval: LoCoMo hit@1 0.6310 → 0.6826, hit@5 0.8870 → 0.9020,
  hit@10 0.9484 → 0.9549, MRR 0.7402 → 0.7784. English stopwords are dropped
  from the query side, inflections are folded on both sides at index time
  (`camped` matches `camping`), and two adjacent query words earn a small bonus
  when a memory contains them adjacent (`pottery class`). PrecisionMemBench total
  72/77 → 74/77. Chinese and LongMemEval are unchanged (D-041).
- LoCoMo: hit@1 0.6826 → 0.7054, hit@5 0.9020 → 0.9086, MRR 0.7784 → 0.7921,
  hit@10 unchanged. A session is rewarded for keeping the question's words in
  one passage — the fraction of distinct query terms that share a 40-token
  window, multiplied into the score. Only ASCII words take part, documents
  shorter than three windows and queries shorter than five terms are skipped;
  each guard exists because its absence regressed a different benchmark.
  Chinese, PrecisionMemBench, LongMemEval and keyword queries against the real
  store were all measured unchanged (D-042).

### Fixed

- The proximity re-rank was first written with two pruning bounds. Both were
  wrong in ways that returned fewer results than asked for — `>` where `>=` was
  needed never assigned the frontier and skipped every document after the first;
  `<=` where `<` was needed dropped documents that tie the k-th place. Fixing them
  was not enough: instrumenting `window_proximity` showed 271.6 calls per query
  out of 272 candidates, in both call shapes, so neither bound ever fired at the
  shipped alpha. The bounds are removed rather than kept as dead code — sixty
  lines that never fire and had already produced two wrong answers.

- `supersede(old, new)` redirects hits to the current memory instead of
  returning nothing when the replacement uses different wording (D-027).
- The PrecisionMemBench harness sizes `top_k` from the names a query contains at
  every length, not only below eight words, and counts only beliefs the case's
  scope can see (D-038).
- `import` rejects an explicit null role, non-string roles and unknown roles
  without a traceback.
- The hosted judge treats a null `message` as no answer and absorbs malformed
  provider bodies.
- Access counts are credited to the turn that actually matched.
- MCP writes keep `tags` on the distilling path.
- `Evidence` keeps positional compatibility for callers that construct it
  directly.

## [0.0.3] - 2026-11-09

- The release workflow scans the built artifact for machine-local content
  before publishing.
- CI fails when PrecisionMemBench or LoCoMo regresses.

## [0.0.2] - 2026-11-09

- Removed author-specific project names from the published package.

## [0.0.1] - 2026-11-09

- First published release: SQLite-backed session retrieval, CLI, MCP server,
  and BM25 with separate read/write tokenizers.
