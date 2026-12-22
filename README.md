# Brain4Agent

**English** | [简体中文](README.zh-CN.md) | [日本語](README.ja.md) | [한국어](README.ko.md)

> **Agents: start here.** [FOR_AGENTS.md](FOR_AGENTS.md) is this page written
> for you — what the store does for an agent, how to install it, how to call
> it, and where it stops being useful.

Long-term memory for agents. CJK-first retrieval, no model in the core path,
and evidence instead of confidence scores.

`pip install "Brain4Agent[precise]"` needs Python 3.11+, plus a 20 MB optional
dictionary. Everything works without it.

---

## Contents

- [What it is](#what-it-is)
- [Install](#install)
- [Quick start](#quick-start)
- [How it works](#how-it-works)
- [Benchmarks](#benchmarks)
- [Running alongside another memory server](#running-alongside-another-memory-server)
- [Against the frontier](#against-the-frontier)
- [Status](#status)
- [Contributing](#contributing)
- [Special thanks](#special-thanks)
- [License](#license)

## What it is

An agent working on a codebase accumulates context: why a decision was made,
which approach failed, where a deployment lives. Brain4Agent stores those turns
in one SQLite file and retrieves them by session.

- **CJK works out of the box.** Character bigrams need no dictionary and no
  segmentation model. The benchmarked numbers are Chinese; Japanese, Korean and
  Vietnamese are supported and tested.
- **The core makes no model calls.** Retrieval is BM25: no API key, no
  accelerator, no cold start, single-digit milliseconds per query.
- **It reports evidence, not verdicts.** A search returns which question words
  the corpus never contained (`corpus_missing`) and which ones a given session
  lacked (`missing_terms`). The caller decides what that means.
- **What is stored is not what is indexed.** A memory keeps its full text; the
  index can hold a narrower, more distinctive version.

Memories also carry `tags` (scope), `superseded_by` (replacement) and `refs`
(one-hop links), supplied by the writer.

## Install

```bash
pip install "Brain4Agent[precise]"   # recommended: adds jieba, hit@1 0.950
pip install Brain4Agent              # zero dependencies: bigrams only, hit@1 0.875
```

Windows and macOS both work; Python 3.11 or newer is required. The package is on
PyPI as <https://pypi.org/project/Brain4Agent/>. To work on the code itself,
`git clone` and `pip install -e ".[precise,dev]"`.

`jieba` is a 20 MB static dictionary. Without it the code falls back to bigrams.

**Windows, non-ASCII input.** The MCP server and the CLI pin their stdin/stdout
to UTF-8, so CJK content works regardless of the console code page. Command
line *arguments* are decoded by Python before any of that runs, though — if you
pass non-ASCII text as an argument, set `PYTHONUTF8=1`.

## Quick start

### CLI

```bash
$ brain4agent exchange \
    "中文查询搜不到记忆，recall 返回空" \
    "根因在 keywords.py 第 443 行，正则不含汉字范围"
stored exchange in session 913bcac81341

$ brain4agent exchange \
    "杭州那台测试机的地址是 203.0.113.42" \
    "部署目录 /opt/demo-app，跑的是 PostgreSQL 14"
stored exchange in session c060a5294037

$ brain4agent search "中文查询为什么搜不到" -k 1
1 sessions for '中文查询为什么搜不到'
  [ 6.73 cov=1.00] 913bcac81341

--- 913bcac81341  score=6.73  coverage=1.00 ---
user: 中文查询搜不到记忆，recall 返回空
assistant: 根因在 keywords.py 第 443 行，正则不含汉字范围
```

A question the store cannot answer:

```bash
$ brain4agent search "杭州测试机上装的是什么数据库" -k 1
1 sessions for '杭州测试机上装的是什么数据库'
  corpus has no: 数据库, 机上
  [ 4.81 cov=0.28] c060a5294037  session lacks: 数据库, 机上
```

Bulk-load an existing history from JSONL (one object per line, `content`
required):

```bash
$ brain4agent import conversations.jsonl
imported 4 turns across 2 sessions
```

```jsonl
{"session_id": "s1", "role": "user", "content": "中文查询搜不到记忆"}
{"session_id": "s1", "role": "assistant", "content": "根因在 keywords.py 第 443 行"}
```

Forgetting is by evidence, not by age, and it is a dry run until you say
otherwise:

```bash
$ brain4agent decay                      # one pass; rows a search returned are skipped
$ brain4agent prune-by-weight            # reports the count, deletes nothing
would remove 12 memories below weight 0.05
(dry run -- pass --apply to delete)
$ brain4agent prune-by-weight --apply    # actually delete
removed 12 memories below weight 0.05
```

`prune-by-weight` exits non-zero instead of deleting when one call would take
more than half the store -- that combination means the floor is wrong, not that
half the memories are worthless. `--force` is the acknowledgement.

What the store repeats, without a model in the loop:

```bash
$ brain4agent duplicates
45 groups, 1013 memories duplicated
   140 copies  the deploy step is documented in docs/deploy.md
           140 sessions
    12 copies  retries need a backoff, not a fixed sleep
            12 sessions
```

It only reports. Two memories can say the same thing and still belong to
different projects, so merging them is your call, not the tool's (D-028).

### MCP server

```json
{"mcpServers": {"brain4agent": {
    "command": "python",
    "args": ["-m", "brain4agent.mcp_server"],
    "env": {"BRAIN4AGENT_DB": "/path/to/brain.db"}
}}}
```

Thirteen tools:

| Tool | Purpose |
|---|---|
| `b4a_remember` | Store one turn; returns a session id. Pass `writer` (your own agent name) so a shared store can tell whose claim it is |
| `b4a_supersede` | Replace an outdated memory with an existing correction; keeps history |
| `b4a_unsupersede` | Undo that link; makes the old memory current again |
| `b4a_recall` | Search; returns sessions with `corpus_missing` and per-session `missing_terms` |
| `b4a_ask` | Retrieve and answer in one step; needs a model, and says so when none is configured |
| `b4a_session` | Read a whole session in order |
| `b4a_stats` | Counts |
| `b4a_reinforce` | Raise one memory's weight; retrieval does this itself when `BRAIN4AGENT_REINFORCE=1` |
| `b4a_forget_decayed` | Decay, then count or delete rows below a floor; **dry run unless `apply` is true** |
| `b4a_duplicates` | Groups of memories saying the same thing; reports, never merges |
| `b4a_grave` | What has been deleted, newest first, with why and when |
| `b4a_restore` | Put deleted memories back; undoes any delete, keeping id and history |
| `b4a_compact` | Reclaim disk space left behind by deletions; **dry run unless `apply` is true** |

`b4a_forget_decayed` refuses to delete more than half the store in one call, and
`decay` skips any memory a search has returned -- both guards exist because
uniform decay at the shipped defaults used to delete every row at 45 passes and
none at 44 (D-055, D-056). Pass `apply: true` to delete; the default reports
what would go.

`b4a_remember` accepts a `writer`: the calling agent's own name, defaulted by
way of its description so each agent passes the name it already signs with
(such as `SpikeBot 007(OpenDesign-LOCAL)`). It is a plain column, not a tag --
agent names contain a space, and tags forbid that. `b4a_recall` rows and
`b4a_session` turns report it back, and `b4a_grave` shows it on archived rows.
Servers started without a `writer` argument fall back to the
`BRAIN4AGENT_WRITER` environment variable, which is empty by default.

To find out who wrote what, pass `writers` to `b4a_recall` (or `--writer` to
the CLI's `search` / `recall-context`, repeatable): only memories whose writer
matches one of the names are returned, and unnamed memories never match a named
one. `b4a_stats` and CLI `stats` print a `writers:` breakdown with counts per
writer (unnamed rows as `(unnamed)`), and CLI `search` prints `writer=...` on
each evidence header when the matched memory has one.

To correct a fact, store its replacement with `b4a_remember`, then call
`b4a_supersede` with `old_id` and `new_id`. Memory IDs are returned by
`b4a_remember`, as `memory_id` in recall evidence, and as `id` in session turns.
Recall follows the replacement even when queried with the old wording;
`b4a_session` keeps both turns and shows `superseded_by` on the old one. The
replacement also inherits the old memory's tags, so a scope-filtered query still
reaches the correction. `b4a_unsupersede` takes the link back if the correction
turns out to be wrong.

The same library is also packaged as an agent [skill](integrations/).

### Library

```python
from brain4agent import MemoryStore

with MemoryStore("brain.db") as store:
    sid = store.new_session()
    store.add("杭州那台测试机的地址是 203.0.113.42", session_id=sid, role="user")
    store.add("部署目录 /opt/demo-app", session_id=sid, role="assistant")

    result = store.search("杭州测试机上装的是什么数据库")
    print(result.corpus_missing)        # ['数据库', '机上']
    print(result.best().coverage)       # 0.28
```

`add_exchange(user=..., assistant=...)` stores a pair as one session. Retrieval
is session-level, not turn-level.

Bulk imports go through `batch()`, which defers the commit to one per group:

```python
with store.batch():
    for turn in turns:
        store.add(turn.text, session_id=turn.sid, role=turn.role)
```

### Optional hosted judge

Off by default. Enabled only when a key is present.

```python
from brain4agent import Judge, MemoryStore

judge = Judge.from_env()          # reads BRAIN4AGENT_JUDGE_KEY; None if unset
if judge:
    r = store.search_judged("question", judge)
    print(r.verdict)              # found / not_found / uncertain
```

`uncertain` is a third state, distinct from `not_found`: a judge that times out
is not evidence that the memory does not exist.

## How it works

```
                write                          read
                  │                              │
        bigrams + dictionary words          dictionary words
                  │                              │
                  ▼                              ▼
          ┌──────────────────────────────────────────┐
          │  SQLite: id, session, role, content,     │
          │          created_at, tokens              │
          └──────────────────────────────────────────┘
                  │                              │
                  ▼                              ▼
           BM25 index (in memory)  →  session-level evidence
                                        + corpus_missing
                                        + per-session coverage
```

### Storage

One SQLite file. Rows are turns; the unit of retrieval is the session. Index
tokens are computed at write time and cached in a column, so rebuilding the
in-memory index is a counting exercise.

```
                       import    rebuild   query
127 turns   44 sessions          3.9 ms   1.8 ms
1016 turns  352 sessions  0.25 s  29 ms   3.7 ms
```

Writes commit in batches. A 1,016-turn import takes 3.8 s one commit at a time
and 0.25 s inside `batch()`.

The rebuild column in that table is the oldest measurement in this README. Two
later changes both live in the rebuild: the phrase pair index (D-041), which
roughly doubles the column, and the sequence cache (D-042). Re-measured on the
same machine against one real store, rebuilding now costs **18.0 ms at 127 turns,
101 ms at 1,016 and 393 ms at 2,925** -- three to four times the numbers above.
The table is kept because its shape is still right and the import column is still
current; use the new figures for anything that depends on open latency (D-043).

The file is SQLite because of the writes, not the reads: retrieval happens in
the in-memory index, while every search credits access counts with one commit,
and the MCP server and the CLI can hold the same file at once. WAL mode means
"one file" is three on disk -- `brain.db`, `brain.db-wal`, `brain.db-shm` -- and
a snapshot must go through SQLite's backup API rather than a file copy, which
leaves the log behind and drops committed rows.

The cost to know about is not the file, and as of 0.2.0 it is no longer the
write-then-read cycle either. A local write extends the index in place instead
of dirtying it, so the first search after a write costs **16.3 ms at 2,930
memories** instead of 408 ms, against 4.4 ms once warm (D-049). Three derived
tables cannot be extended, because every idf is a function of the document
count; that pass is deferred to the next query and costs 11.3 ms, already
inside that 16.3 ms. Resident memory is the other ceiling -- 145 bytes per
index token, about 1.2 GB at 100k memories. Both belong to the in-memory index
layer, not to SQLite (D-043).

### Read/write tokenizer split

Indexing and querying use different tokenizers. Measured over a 3×3 grid of
index strategy against query strategy (D-019), then two changes on top of the
best cell (D-037):

| index | query | hit@1 | MRR |
|---|---|---|---|
| bigram | bigram | 0.825 | 0.891 |
| jieba | jieba | 0.875 | 0.911 |
| bigrams + words | words | 0.925 | 0.940 |
| **bigrams + words** | **words − question words** | **0.950** | **0.961** |

The last row adds two things the 3×3 grid did not test: interrogatives are
removed from the query side, and a session's best three turns are folded into
one score. Both are measured in
[D-037](docs/decisions.md#d-037-query-side-question-words-and-session-folding);
the first 3×3 grid is [D-019](docs/decisions.md#d-019-index-wide-query-narrow).

English gets the same treatment one language over (D-041): query-side stopwords
(`when`, `the`, `for`), inflection folding on both sides (`camped` matches
`camping`), and a small bonus when two adjacent query words appear adjacent in a
memory (`pottery class` outranks the same two words scattered). The stemmer
runs at index time, not in the stored token column, so an existing database
needs no migration. Chinese is untouched by all three — its bigrams already
index adjacency, and the rules refuse non-ASCII terms.

### Where the words sit

BM25 counts occurrences. It cannot tell a session that is *about* an event from
one that mentions the same words in passing. On LoCoMo's 486 misses, 417 had the
right session inside the top ten and **188 had it at rank 2**, usually within a
few percent of the winner (D-042).

So a document also earns a bonus for keeping the question's words together: the
fraction of distinct query terms that share a window of 40 index tokens,
multiplied into the score. It is not coverage reweighted — coverage asks
*whether* a session has the words, and four separate attempts to use it as a
post-hoc term were flat or worse (D-020, D-024, D-039, D-041). This asks
*where* they are, which is a fact the index throws away.

Three guards, each from a measurement that regressed without it: only ASCII
words take part (Chinese bigrams already index adjacency), documents under
three windows are skipped (a one-sentence belief has no passage), and queries
under five terms are skipped (two to four words is a lookup — on a real store
the bonus cost 0.043 hit@1 there and nothing anywhere else, D-042).

### Evidence, not verdicts

- **`corpus_missing`** — a content word from the question appears nowhere in the
  stored corpus.
- **`missing_terms`** (per session) — which question words that session lacked.
- **`term_frequencies`** — how many sessions each question word appears in. A
  word present in 453 of 2898 memories is neither missing nor misspelt; it is
  too common to separate anything, and the query needs another word (D-039).
- **`related_terms`** — up to five words the top sessions use that the query did
  not. The third word a two-word query needs, taken from the corpus (D-040).

Whether to refuse is the caller's decision; the store reports the fact.

## Benchmarks

All numbers are reproducible from the `bench/` scripts, which import the
shipping code rather than a copy of it.

### LongMemEval (English) — retrieval

470 answerable questions over the `s` variant (average haystack 493 turns):

```
hit@1    0.8660
hit@5    0.9511
hit@10   0.9660
MRR      0.8990
```

`python -m bench.run_longmemeval --dataset s`. `bench/data/` is fetched by
`bench/fetch_data.py` (264 MB, not committed).

These use the harness's bigram/bigram configuration. The store's own
configuration (wide index, words minus question words, fuzzy) scored 0.8596 on
the same 500 tasks and took 8× longer, so LongMemEval keeps bigrams — measured,
not assumed.

Across three benchmarks:

| benchmark | metric | this store | best third-party |
|---|---|---|---|
| LongMemEval `s` | hit@10 | 0.9660 | — |
| PrecisionMemBench | active | **42/43** | 18/43 (open-knowledge-format) |
| PrecisionMemBench | total | **74/77** | 36/77 (open-knowledge-format) |
| LoCoMo | hit@1 | **0.7054** | not comparable |

### PrecisionMemBench — retrieval precision

77 single-turn cases over 35 beliefs. No generation model and no judge: the
answer is the set of belief IDs the store returns. `active` is the honest
column, because 33 of the 77 cases pass with an empty store.

```
active  42/43 = 0.9767     cases that need query-dependent retrieval
 total  74/77 = 0.9610     including cases any store passes
```

Three changes lifted this from 34/43 and 64/77. The result set is now sized from
the names a query contains at every length, and only from beliefs the case's
scope can see — the old rule forced `top_k=1` below eight words and counted
out-of-scope beliefs. Whole-word name matching replaced substring matching, so
`pipe` no longer matches inside `pipeline`. A fuzzy query path then matches a
misspelt English word against a corpus word one edit away (`typscript` →
`typescript`, `mongod` → `mongodb`). See
[D-038](docs/decisions.md#d-038-sizing-the-result-set-and-matching-one-edit-away).
Two more cases came with the English query folding in
[D-041](docs/decisions.md#d-041-english-query-folding-stopwords-stems-and-adjacency):
a query's grammar is not a memory, so dropping `what` and `the` from the query
side keeps a scope-bleed belief out of the result set.

Official table, from the benchmark's own site (`tenureai.dev/benchmark`):

```
System                  Active    Total
----------------------  ------    -----
tenure (the authors)    43/43     77/77
this store              42/43     74/77
open-knowledge-format   18/43     36/77
atomicmemory             5/43     16/77
supermemory              2/43     15/77
yourmemory               0/43     21/77
gbrain                   0/43     11/77
hindsight                0/43     11/77
zep                      0/43      9/77
agentmemory              0/43      9/77
cognee                   0/43      9/77
mem0                     0/43      9/77
a-mem                    0/43      7/77
```

Best third-party result on both columns. The benchmark's own reference
implementation scores 43/43 and 77/77.

### LoCoMo — retrieval

1540 questions over 272 sessions, 5882 turns.

```
hit@1   0.7054
hit@5   0.9086
hit@10  0.9549
MRR     0.7921
```

`python -m bench.locomo.run` — no model, data committed. These are session
retrieval rates, not answer accuracy under an LLM judge, so they are not
comparable to published LoCoMo numbers.

Indexing turns instead of sessions costs 2.5 points of hit@1 (0.6022 → 0.6310),
same tokenisers and scoring — measured before D-041 and D-042 raised both.

By category (hit@1): open-domain 0.7919, temporal 0.6906, single-hop 0.5445,
multi-hop 0.4494. The last two are lookups of a single fact inside a session,
which is why the proximity bonus in [D-042](docs/decisions.md#d-042-proximity-where-the-query-words-sit-not-just-whether-they-appear)
turns itself off for short queries: it helps a question that names an event and
hurts one that names a fact.

### Chinese benchmark

59 questions (40 answerable, 19 unanswerable), 44 sessions.

| metric | bigram/bigram | current |
|---|---|---|
| hit@1 | 0.825 | **0.950** |
| hit@5 | 0.950 | **1.000** |
| hit@10 | 1.000 | 1.000 |
| MRR | 0.891 | **0.961** |

`current` is index `bigrams + words`, query `words minus interrogatives`, and
sessions folded from their best three turns (D-037). hit@10 is saturated; only
hit@1 and MRR discriminate.

### Where the Chinese number stops holding

**0.950 describes 44 sessions. Dense near-duplicates collapse it.**

| corpus | hit@1 | hit@5 |
|---|---|---|
| 44 sessions | 0.950 | 1.000 |
| +300 same-topic sessions | 0.000 | 0.000 |

Asked which file and line caused a bug, a vague session saying "some file, some
line" outranks the one saying `keywords.py line 443`. Supplying the gold
session's own file names, line numbers and commit hashes recovers 15%:

| query | hit@1 |
|---|---|
| question only | 0.000 |
| + 3 oracle entities | 0.150 |

Read the top five, weight `corpus_missing` over raw score, and tag your
memories — scope, kind, what supersedes what. The fix is at write time; four
query-side attempts are in [D-020](docs/decisions.md#d-020-bag-of-words-retrieval-degrades-on-dense-same-topic-corpora)
and [D-021](docs/decisions.md#d-021-oracle-entities-recover-15-the-failure-is-not-missing-literals).

### Abstention

At the natural operating point of `corpus_missing`:

| approach | keep | refuse | latency | resident |
|---|---|---|---|---|
| BM25 only | 1.000 | 0.000 | 0.22 ms | 0 |
| **corpus_missing** | **0.875** | **0.632** | ~0 | 0 |
| local 2B | 0.750 | 1.000 | 0.77 s | ~1 GB |
| local 9B | 0.950 | 0.895 | 1.5–2 s | 15.2 GB |
| hosted `deepseek-flash` | 0.925 | 1.000 | 0.81 s | 0 |

A 0.875 keep rate means 12.5% of answerable questions would be refused
automatically, so the signal is reported rather than acted on. A hosted judge
adds 0.81 s per lookup — 24 seconds across 30 lookups in one task.

## Running alongside another memory server

**Do not enable two memory MCP servers in the same agent.** With
`neural-memory` and `b4a` both loaded, an agent queried the other server and
reported "memory has no record of this" while five relevant memories sat in
`b4a`. Use one memory server per agent, or names that make the choice
unambiguous.

## Against the frontier

| Capability | Status here |
|---|---|
| Structured memory (typed facts, preferences, entities) | **Partial.** `kind` is a free-form label, `tags` are scopes, `refs` are links. No schema, no validation. |
| Temporal / graph memory (validity windows, relation evolution) | **Partial.** Facts are bitemporal: a half-open `[valid_from, valid_to)` axis for when something was true and a half-open `[known_from, known_to)` axis for when this store believed it, queried by `as_of` and `known_as_of` and composable (D-047, D-054); `supersede` closes the validity window at the replacement's start and the belief at the replacement's `known_from`. What is missing is the graph: one-hop `refs` (4/4 on PrecisionMemBench), no relation evolution across hops and no query-time traversal (D-024). |
| Conflict resolution | **Built.** `supersede(old, new)`; the replaced memory stops surfacing. PrecisionMemBench supersession category: 3/3. |
| Write-path deduplication / pattern extraction | **Not built.** Extraction exists (`remember()`) and is **off by default** (D-023). Repetition is reported by `duplicates_of` (one memory) and `duplicate_groups` (whole store, on CLI `duplicates` and MCP `b4a_duplicates`); nothing is ever merged (D-028, D-057). |
| Multi-retriever fusion | **Not built.** One retriever: BM25. |
| Forgetting / consolidation | **Partial.** `prune(keep_sessions=N)` is recency-based size control. `decay` and `prune_by_weight` are on the CLI (`decay`, `prune-by-weight`) and in MCP (`b4a_forget_decayed`), both guarded: `decay` skips memories a search has returned, and pruning refuses to delete more than half the store unless told to, so the 45-pass wipe D-055 measured cannot happen. **Dry run by default** -- `--apply`/`apply: true` is required to delete. **Every delete is reversible.** All three delete paths archive the row first, so `grave` / `b4a_grave` shows what went and `restore` / `b4a_restore` puts it back with its original id, weight, access count and tags. Consolidation is still absent: nothing merges or summarises. |
| Cross-session aggregation | **Partial.** `duplicates` / `b4a_duplicates` groups memories that say the same thing, across sessions, with no model in the loop: 1013 of 2999 rows (33.8%) on the real store fall into 45 groups, the largest holding 140 copies. Reports only; nothing is merged. Topic-level aggregation is still absent -- a SimHash similarity pass adds 36 rows to that 1013, so grouping on exact text is the whole of what the repetition supports (D-057). |
| Proactive recall | **Partial.** `recall-hook` injects memory into CodeWhale's `message_submit`; `recall-context` covers any other client-side hook. No scheduler, so nothing arrives outside a hook. |
| Multimodal | **Not built.** |
| Hallucination defence | **Partial.** Evidence/verdict separation, `corpus_missing`, three-state judge. Nothing detects a wrong answer produced from a correct retrieval. |
| Reproducibility of published numbers | **Strong.** Three benchmarks, two with no model in the loop. |

## Status

Library, CLI and MCP server are complete for add, search, supersede, and
forget-by-weight.

**Now on the product surface:** `reinforce`, `decay` and `prune_by_weight` are
reachable as CLI `reinforce` / `decay` / `prune-by-weight` and as MCP
`b4a_reinforce` / `b4a_forget_decayed`. The destructive step is a dry run unless
`--apply` is passed, pruning refuses to delete more than half the store in one
call, and decay skips memories a search has returned -- the guards that keep
the measured 45-pass wipe from happening (D-055, D-056).

**Also on the product surface:** repetition, which was the one part of
cross-session aggregation that needs no model. CLI `duplicates` and MCP
`b4a_duplicates` print the groups of memories saying the same thing, with a
count and a session count per group. They report and never merge: telling two
memories are one statement is the caller's call (D-028), and a run against the
real store puts 1013 of 2999 rows (33.8%) into 45 groups (D-057).

**Deletion has an undo.** `grave` and `restore` on the CLI, `b4a_grave` and
`b4a_restore` over MCP. All three delete paths -- `prune`, `prune_by_weight`,
`forget_session` -- archive the row into a `graveyard` table in the same
transaction as the delete, so nothing the store removes is beyond recall and a
restored memory keeps its id, weight, access count and tags rather than coming
back as a blank 0.5 (D-060). Forgetting still frees the index; that was always
the point, and durability was the thing missing.

The archive is capped at 1000 tombstones and expires the oldest first, so a
store that prunes in a loop stops growing instead of keeping a second copy of
everything it ever dropped. `stats` reports the archived count next to the live
ones, because a store that only counts live rows looks empty after a prune while
the bytes are still there (D-061).

`compact` gives the bytes back. Deleting rows never shrinks the SQLite file and
in WAL mode the deletes sit in the log, so a pruned store can be *larger* than
before -- measured, 300 rows pruned to 5 left 4.4 MB on disk of which 4.1 MB was
WAL. `compact` / `b4a_compact` runs VACUUM then `wal_checkpoint(TRUNCATE)`; on
that store it took the total to 401 KB, a 90.9% reduction. Either statement alone
changed nothing. Dry run by default (D-063).

**The store tells you when it is worth running.** `stats` and `recall` return a
`compaction` key when the file is carrying enough free pages to be worth a
rewrite -- at least 30% free *and* at least 256 KB. The signal is SQLite's
freelist, not the WAL: a store that has never deleted anything reaches 4.1 MB of
WAL from ordinary writes, because `wal_autocheckpoint` bounds it there, so a
hint keyed on WAL size would fire on every healthy store. A store that only ever
writes sits at freelist 0. Nothing runs automatically; the hint is evidence and
the call is yours (D-064).

**Still library-only:** `duplicates_of` has **zero** occurrences in `cli.py`
and `mcp_server.py`. It answers "what looks like this one memory" and is not on
the search path; the store-wide question goes through `duplicate_groups`.

**New:** near-duplicate detection (`duplicates_of`, SimHash; reports, does not
merge, and is not on the search path) and a guarded weight signal (`reinforce`,
`decay`, `prune_by_weight`, now on both CLI and MCP). Retrieval drops question
words from the query side, folds a
session's best three turns into one score, and matches an unknown English word
one edit away from a corpus word (D-037, D-038). English queries also drop
stopwords, fold inflections, and reward word adjacency (D-041) — LoCoMo hit@1
0.6310 → 0.6826 and PrecisionMemBench total 72/77 → 74/77, with the Chinese
number unchanged. A session is also rewarded for keeping the question's words
in one passage (D-042) — LoCoMo hit@1 0.6826 → 0.7054 and MRR 0.7784 → 0.7921,
with the Chinese benchmark, PrecisionMemBench, LongMemEval and keyword queries
against the real store all measured unchanged.

**New:** a fact is true for a window, and believed for a window — two axes, not
one. `add(...)` takes `valid_from` and `known_from`; `supersede` closes the
replaced validity window at the replacement's start and the replaced belief at
the replacement's `known_from`, because hearing about a change is a separate
event from the change. `search(..., as_of=)` ranks only what was live at that
instant, `search(..., known_as_of=)` ranks only what this store believed then,
and passing both requires the answer to have been both (D-047, D-054). Every
window is half-open, so the switch instant belongs to exactly one fact, and an
empty dated result names the cause it actually had — absent from the corpus,
not true then, or not yet believed — the same split D-018 spent 27 false
refusals separating.

**Not built:** cross-session synthesis, multimodal, schema on `kind`,
multi-retriever fusion, a recall scheduler, query-time traversal across `refs`.
Repetition is reported (`duplicates`) but not merged (D-057). The graveyard
keeps at most 1000 tombstones; past that the oldest deletions are gone for good,
so `restore` only reaches back that far (D-061). `compact` is the only thing
that shrinks the files -- deleting rows never does (D-063).

**Measured and rejected:** query-time graph traversal (D-024), write-time
extraction (D-023), chunking LoCoMo sessions for retrieval (D-037), running
LongMemEval on the store's own tokenisers (D-037), minimum-span and
early-position re-ranks (D-042).

Release history is in [CHANGELOG.md](CHANGELOG.md). The
[decision log](docs/decisions.md) records 57 entries; the
[research notes](docs/research.md) and [landscape analysis](docs/landscape.md)
cover the field.

## Contributing

```bash
python -m pytest tests/ -q
python -m ruff check src bench tests
python -m ruff format --check src bench tests
python -m bench.zh.e2e
python -m bench.pmb.run
python -m bench.locomo.run
```

`bench/zh/e2e.py` should report `hit@1 0.9500`; `bench.pmb.run` `pass 74/77`;
`bench.locomo.run` `hit@1 0.7054`. Lower is a regression. The last two need no
API key and no network. Changes to a design decision belong in
`docs/decisions.md` as a new entry, with the measurement that justifies it.

## Special thanks

To [nhadaututtheky](https://github.com/nhadaututtheky) for
[neural-memory](https://github.com/nhadaututtheky/neural-memory). This project
began as a bug fix there: a Chinese query returned nothing because the keyword
regex had no Han range. Its brain is also the corpus for `bench/nmem/`.

## License

Apache-2.0. See [LICENSE](LICENSE).
