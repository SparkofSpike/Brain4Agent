# Design Decisions

Each entry records the context, the options considered, the measurement that
decided it, and what it cost. Rejected hypotheses stay in the log: "tried and it
failed" is different from "never tried", and the difference saves the next
person a week.

---

## D-001 Evaluation before implementation

**Date:** 2026-11-06
**Status:** Done

**Context**

The project had a motivating failure — a memory system returning "no relevant
memories" for a Chinese query while the index held eighteen matching entries.
There was no way to tell a fix from a coincidence, because nothing was measured.

**Options**

1. Write the memory system first, designed from the papers, and evaluate later.
2. Build the benchmark first, establish a baseline, and let the numbers decide
   what to write.

**Evidence**

"No relevant memories" is a plausible output. Without a quantitative acceptance
criterion, "fixed" is a feeling.

**Decision**

Option 2. Stage 0 builds evaluation only and does not touch the implementation.
Stage 1 writes core code, and only where Stage 0 showed a problem.

**Consequences**

Two days spent on measurement before any feature. In exchange, every later
claim in this document has a number behind it.

---

## D-002 LongMemEval rather than a homegrown benchmark

**Date:** 2026-11-06
**Status:** Done

**Context**

A benchmark is needed; building one from scratch is a research project of its
own and would measure the benchmark as much as the system.

**Evidence**

- LongMemEval (arXiv:2410.10813, ICLR 2025): 500 questions, 6 categories,
  official cleaned release.
- Downloadable (`xiaowu0162/longmemeval-cleaned`, MIT).
- The original release has sessions whose noise interferes with answer
  correctness; the cleaned version fixes it.

**Decision**

Use the cleaned release. Do not use the original.

**Consequences**

It is English. A Chinese benchmark has to be built separately — recorded as
D-006.

---

## D-003 Identify abstention by the `_abs` suffix, not by `question_type`

**Date:** 2026-11-06
**Status:** Done (after a wrong first reading)

**Context**

The dataset contains unanswerable questions and they need to be identified.

**The mistake**

No `abstention` value appears among the six `question_type` categories, which
was read as "this benchmark has no abstention questions". That conclusion was
wrong.

**Evidence**

Questions whose `question_id` ends in `_abs` number **30**, spread across four
`question_type` values:

```
multi-session         12
single-session-user    6
temporal-reasoning     6
knowledge-update       6
```

**Decision**

`is_abstention = question_id.endswith("_abs")`.

**Consequences**

`question_type` classifies *how a question is asked*; abstention is a property
of *whether an answer exists*. The two are orthogonal. Filtering one dimension
by the other silently drops an entire class of samples — the same category of
failure the project exists to avoid.

---

## D-004 Zero dependencies until one lifts a specific number

**Date:** 2026-11-06
**Status:** In force

**Context**

Should the first commit pull in jieba, numpy, or a vector store?

**Reasoning**

Stage 0 exists to measure. Every library added before the first number is a
variable that can mask a real result. A baseline is only useful if nobody has to
trust it; BM25 is from 1994 and easy to verify.

**Decision**

`dependencies = []`. BM25 written by hand, Chinese handled with character
bigrams.

**Exit condition**

A benchmark number showing "adding X lifts Y". When that happens, add it and
record the decision here. jieba met this bar later (D-019).

---

## D-005 Character bigrams for Chinese, not dictionary segmentation

**Date:** 2026-11-06
**Status:** Partially validated, later superseded by D-019

**Context**

Chinese has no whitespace. Any tokeniser that splits on non-word characters
collapses a Han query to a single token, which matches nothing.

**Options**

1. jieba — dictionary plus HMM, ~20 MB, pure Python.
2. Character bigrams — no dictionary, O(n).
3. A vector model — heavy.

**Argument for bigrams**

- Never returns zero tokens for Han text, which is the failure mode to avoid.
- No dictionary means no unknown-word problem: proper nouns (`覆巢演出`,
  `角色管理页`) are never mis-segmented.
- Costs index size (n characters → n−1 bigrams) and some precision.

**Noise reduction that shipped**

A bigram made entirely of function characters is dropped. Runs are **not**
split character by character: `社会`, `会议`, `用户` survive; `的了`, `是在` do
not. This specific trade came from an earlier failure in which splitting on
function characters destroyed 36 of 49 common words.

**Status**

Unvalidated at the time, because no Chinese benchmark existed. D-006.

---

## D-006 A Chinese benchmark is debt that had to be taken

**Date:** 2026-11-06
**Status:** Resolved by D-009

**Context**

None of the eight surveyed papers handle CJK; LongMemEval and LoCoMo are
English throughout.

**Consequences**

- The Chinese tokenisation strategy (D-005) could not be validated.
- The "Chinese-first" positioning had no evidence behind it.

This was the largest open problem in the project at the time.

---

## D-007 Retrieval is not the bottleneck

**Date:** 2026-11-06
**Status:** Measured

**Context**

The original premise for building a new system was that retrieval is the hard
part.

**Evidence**

BM25, zero dependencies, 470 answerable questions, haystack averaging 493 turns:

```
hit@1     0.866
hit@5     0.9511
hit@10    0.966
recall@10 0.9087
mrr       0.899
complete misses  16 / 470
```

By question type:

| question_type | n | hit@10 | mrr |
|---|---|---|---|
| knowledge-update | 72 | 1.000 | 0.9769 |
| single-session-assistant | 56 | 1.000 | 1.0000 |
| single-session-user | 64 | 1.000 | 0.9701 |
| multi-session | 121 | 0.975 | 0.8973 |
| temporal-reasoning | 127 | 0.945 | 0.8786 |
| single-session-preference | 30 | 0.800 | 0.4656 |

**Decision**

Retrieval is not a reason to rebuild. A thirty-year-old algorithm with no
dependencies reaches 96.6% hit@10 on realistic haystacks.

**Consequences**

One of the main justifications for the project was removed. The weakest category
is `single-session-preference` (mrr 0.47), which is not a retrieval problem: it
asks the system to infer a preference, not to locate a session containing a
keyword.

---

## D-008 Scores are not an abstention signal

**Date:** 2026-11-06
**Status:** Measured, hypothesis rejected

**Context**

If the top-1 BM25 score separated answerable from unanswerable questions, a
single threshold would implement abstention and Stage 1 would be cheap.

**Evidence**

Top-1 raw scores over 500 questions:

```
abstention n=30   min= 9.61  median=19.67  max= 43.38
answerable n=470  min= 9.35  median=25.23  max=135.49
```

The distributions overlap almost completely. Abstention questions reach 43,
higher than more than half the answerable ones.

The reason is structural: every abstention question carries a decoy — it asks
about a hamster when only a cat was mentioned, or about Korea when only Japan
came up. Decoy and question share vocabulary, so BM25 scores them highly.

Threshold sweep (full curve in `bench/results/abstention-probe.json`):

| threshold | refuse | keep | balanced |
|---|---|---|---|
| 0 | 0.000 | 1.000 | 0.500 |
| 18 | 0.467 | 0.736 | 0.601 |
| **24** | **0.833** | **0.543** | **0.688** |
| 44 | 1.000 | 0.157 | 0.579 |

Best balanced score is 0.688 against a random baseline of 0.5, and reaching it
discards **46% of normal queries**.

**Decision**

Score thresholds cannot implement abstention. This is not a tuning problem; the
signal does not exist.

**Consequences**

Abstention requires modelling whether a memory **answers** the question, not
whether it **contains** related words. That is comprehension, not ranking. Stage
1's first task was fixed here, with a quantitative target: raise refusal without
dropping keep below 0.95.

---

## D-009 Chinese benchmark: 59 questions over a shared corpus

**Date:** 2026-11-06
**Status:** Built

**Context**

Eight papers, all English benchmarks, no evidence for a Chinese-first claim.

**Approach**

`bench/zh/build.py` writes 30 sessions (127 turns) and 59 questions (40
answerable, 19 abstention) by hand. Content is drawn from real agent working
memory, not machine-translated — translation preserves English sentence
structure and erases exactly the property under test.

**One shared corpus, not one haystack per question.** The real situation is one
agent with one project library; every question searches the same memories. This
is harder and more honest.

**Abstention questions carry decoys.** Each asks about something never
mentioned, while the corpus mentions something similar. A question about a
completely unrelated topic is free to answer and flatters any threshold.

**Manual review found real errors.** `zh048_abs` asked "how many seconds is the
global budget" while the corpus explicitly stated 380 seconds — that question
was answerable, and was removed. `zh041_abs` was a mixed question and was
narrowed to its unanswerable half. All 19 abstention questions were checked
against top-2 retrieval to confirm the answer is genuinely absent.

**Added difficulty.** 14 sessions have entity-swapped hard negatives (`s01v`
and so on), taking the corpus from 30 to 44 sessions. Same topic, different
facts — a real memory library has three projects with a media-submission page.

**Limits**

44 sessions is small; hit@10 saturates at 1.0. **hit@1 is the discriminating
metric.**

---

## D-010 Bigrams are adequate; jieba is more precise

**Date:** 2026-11-06
**Status:** D-005 partially confirmed

**Evidence**

59 Chinese questions, same BM25:

| metric | bigram | jieba |
|---|---|---|
| hit@1 | 0.825 | **0.875** |
| hit@5 | 0.950 | 0.950 |
| hit@10 | **1.000** | 0.975 |
| MRR | 0.8911 | **0.9098** |
| complete misses | **0** | 1 |

**Decision at the time**

Keep bigrams as the default: equal or better recall, zero dependencies, no
mis-segmentation of proper nouns. jieba stays as a measuring instrument in
`bench/zh/compare_tokenizers.py`.

**Hypothesis rejected**

Dictionary segmentation was expected to improve the abstention signal. It does
not — 0.696 against 0.695. The abstention bottleneck is not segmentation.

**Superseded**

D-019 later showed the real answer is not "pick one" but "use different
tokenisers on each side".

---

## D-011 Return evidence, not verdicts

**Date:** 2026-11-06
**Status:** Architecture fixed

**Context**

D-008 ruled out score thresholds. Can a local model decide instead?

**It can, and it should not be the library's job.**

A local model asked "does this evidence contain what the question needs?", over
the 59 Chinese questions:

```
Stage 0 (always answer)    keep 1.000   refuse 0.000
with model judgement       keep 0.950   refuse 0.895   <- target met
```

The cost: `qwen3.5:9b` holds 15.2 GB resident. The machine has 23.6 GB, and a run
locked it up entirely. `4b` needs 9 GB and reaches keep 0.92. `2b` needs 1 GB and
reaches keep 0.75.

**Why the memory system should not do this**

The caller is an agent. It already has a model. Starting a second one to ask
"is this memory relevant" is duplicated spend, not a feature, and it turns a
tens-of-megabytes library into a fifteen-gigabyte service — the wrong shape for
a memory store.

**Architecture**

```
memory system                        caller (agent)
─────────────                        ──────────────
retrieve → rank                      receives evidence + missing terms
each with: score / coverage / gaps   judges with the model it already has
no model, no inference, tens of MB   or shows the gaps to a human
```

`missing_terms` is the key field — not a score, specific words:

```
answerable:   what is the address and deploy directory?   cov=1.00  no gaps
unanswerable: which database is installed on it?          cov=0.44  missing ['数据库']
```

A caller reading `missing: 数据库` can decide without any extra inference.

**Ceiling of non-model approaches, all measured**

| signal | refusal at keep ≥ 0.95 |
|---|---|
| BM25 top-1 score | ~0 |
| IDF-weighted coverage | ~0 |
| unseen-word ratio (bigram) | ~0.05 |
| unseen-word ratio (jieba) | 0.105 |
| word-level coverage | ~0.10 |
| local LLM judgement | 0.895 |

An order of magnitude apart. Abstention is the caller's decision, made from
evidence. The memory system's responsibility is to make the evidence clean.

**What this gives up**

Out-of-the-box abstention. The cost lands on the caller — which is the party
that should carry it.

**Tokenizer consequence**

`missing_terms` needs real words, not bigrams: `数据库` split into `数据` and
`据库` loses the signal, because `数据` appears elsewhere. Word extraction uses
jieba (a static dictionary, not a model, no inference cost); retrieval keeps
bigrams for their recall. Without jieba, extraction falls back to bigrams and
the report is noisier but still correct.

---

## D-012 QPP and classifiers: tried, insufficient

**Date:** 2026-11-07
**Status:** Measured, both routes closed

**Context**

D-011 handed abstention to the caller. Before doing so, how far can a zero-model
approach actually get? Information retrieval has a subfield for this — Query
Performance Prediction — and its classical methods are purely statistical, which
is exactly the right shape.

**Evidence**

59 Chinese questions, refusal rate at keep ≥ 0.95:

| method | refusal | source |
|---|---|---|
| NQC | 0.158 | Shtok et al. 2012 |
| UQC | 0.158 | same |
| WIG | 0.000 | Zhou & Croft 2007 |
| Clarity | 0.105 | Cronen-Townsend et al. 2002 |
| top1 − top10 margin | 0.105 | this project |
| 13 features + logistic regression + LOOCV | **0.211** | this project |
| local LLM | 0.895 | D-011 |

**The literature agrees.** arXiv:2504.01101 (Chifu et al., 2025) tested QPP
across four collections and four retrievers: predictors correlate poorly with
actual performance, are collection-sensitive, and "selective query processing
offers only marginal gains".

**Root cause**

QPP predicts **ranking quality**, not **whether an answer exists**. A query can
retrieve the most relevant session perfectly while that session contains no
answer — which is precisely how abstention questions are constructed. Predicting
one thing and needing another.

**Why the classifier does not close the gap either**

Thirteen features reach 0.211, twice any single feature, still a quarter of a
model's refusal rate. The strongest weight is `t_howmany` ("how many / how many
times", +0.859): questions asking for a specific number are more often
unanswerable. But deciding whether 数据库 and 部署目录 name the same concept
requires semantic understanding that counting cannot supply.

**Decision**

Zero-model abstention ceiling is 0.211. Any such capability ships labelled
best-effort, not as a guarantee. Real adjudication belongs to the caller.

---

## D-013 The gap is Chinese, no model, and a single file

**Date:** 2026-11-07
**Status:** Surveyed

**Context**

Before building in a crowded space, find out what is actually missing. Full
analysis in `docs/landscape.md`.

**Findings**

- **TencentDB-Agent-Memory**: 30,584 stars, TypeScript, MIT. A team-level memory
  hub with four asset types. Installation begins by filling in two sets of LLM
  parameters — a hard dependency on a model.
- **causal-memory**: 104 stars, Rust, Apache-2.0, 368 tests, still active. Causal
  edges, spreading activation, consolidation, its own benchmark. Uses local ONNX
  embeddings — not an LLM, still a model. Self-reports that factual recall is not
  its strength (LongMemEval-S 76.4% against mem0's 94.4%). No Chinese support, no
  abstention.
- mem0 / Zep / Letta / Cognee: all require embeddings or an LLM.

**Decision**

1. Do not rebuild the causal model — causal-memory has 368 tests; using it beats
   duplicating it.
2. Narrow the positioning to **Chinese + no model + single SQLite file**. No
   project occupies all three.
3. Borrow from causal-memory's write path (raw turns into an audit table, distilled
   facts into a graph) without copying its architecture.

**Honest caveat**

This is a technical gap, not a validated demand. How many users would trade
accuracy to avoid a model is unknown.

---

## D-014 A hosted API works, but not on the hot path

**Date:** 2026-11-07
**Status:** Measured

**Context**

Local models either lock up the machine (9B / 15 GB) or miss the target (2B /
keep 0.75). Does a hosted API avoid that trade?

**Evidence**

`deepseek-flash`, 59 Chinese questions, one retry:

```
keep_rate    0.925      (target 0.95 -- short by one question)
refuse_rate  1.000
errors       0 / 109 calls
latency      mean 0.807s  median ~0.6s  max 1.611s
tokens       213.8 / call
```

Comparison:

| approach | keep | refuse | latency | resident |
|---|---|---|---|---|
| BM25 only | 1.000 | 0.000 | 0.22 ms | 0 |
| local 2B | 0.750 | 1.000 | 0.77 s | ~1 GB |
| local 9B | 0.950 | 0.895 | 1.5–2 s | 15.2 GB |
| hosted `deepseek-flash` | 0.925 | 1.000 | 0.81 s | 0 |

Zero resident memory for near-9B accuracy. That is its only advantage, and it is
a real one.

**What went wrong in the integration**

1. `deepseek-chat` returned HTTP 503 "Service is too busy" throughout.
   `deepseek-flash` worked.
2. `deepseek-flash` is a reasoning model and emits `reasoning_content` first.
   With `max_tokens=8` the reasoning consumed the budget and `content` came back
   as an empty string — indistinguishable from a refusal unless you know. 256 is
   the working value.
3. Without retries, 5–6% of calls failed (500, 503, literal `null` body). One
   retry took 109 calls to zero failures. **Retry is required, not an
   optimisation.**
4. One run without a timeout produced a 363-second call. Timeout is now 30 s, and
   a timeout counts as "no judgement", never as "no answer".

**Why it is still not the answer for the hot path**

0.81 s × 30 memory lookups per task is 24 seconds of added latency, spent on a
judgement the calling agent could make while it is already reasoning. Duplicated
inference, serialised.

Cost is not the obstacle: 214 tokens per call, roughly ¥0.0001. Latency is.

**Decision**

Available as an optional enhancement, off by default, enabled only when a key is
configured. Requires retry, short timeout, and caching together.

---

## D-015 Benchmarks import the shipping code

**Date:** 2026-11-08
**Status:** Done

**Context**

Stage 0 had its own `tokenize` and `BM25` in `bench/retrieval.py`. Once those
moved into `src/brain4agent/`, two copies existed.

**The risk is not theoretical**

Two copies drift. The benchmark keeps scoring a version nobody ships, and the
README describes an implementation that no longer runs. An earlier project
failure came from exactly this shape: write and query paths tokenising
differently while tests covered only one path.

**Decision**

`bench/retrieval.py` re-exports from `brain4agent.tokenize` and holds no
implementation. A benchmark that scores code nobody ships is a story about the
past.

**Consequences**

`bench/` now depends on `src/`. `pyproject.toml` sets `pythonpath = ["src"]` so
the scripts run from a checkout.

**Superseded by D-035.** The exception above did not last: by the time it was
re-examined, `bench/zh/evidence.py` had no benchmark caller left -- only the
evidence tests imported it -- so it was deleted and those tests now run against
`brain4agent.evidence` and `MemoryStore.search`.

---

## D-016 The hosted judge has three outcomes, not two

**Date:** 2026-11-08
**Status:** Done

**Context**

D-014 established that a hosted judge works but is slow. Whether and how to
integrate it.

**Decision**

Integrate with three constraints:

1. **Off by default.** `Judge.from_env()` reads `BRAIN4AGENT_JUDGE_KEY` and
   returns `None` when unset. The core path `store.search()` never touches the
   network.
2. **Three states.** `search_judged()` returns `found`, `not_found`, or
   `uncertain`.
3. **Retry and timeout are built in**, not configurable away. Thirty seconds and
   one retry, because D-014 measured both as necessary.

**Why the third state exists**

With two states, a judge that times out has to be reported as `not_found`. During
an outage the system would then tell a user "I never recorded this" — while
actually not knowing.

That is the failure this project exists to fix, in a better suit: not an empty
list, but a confident wrong conclusion.

**Implementation note**

`max_checks` bounds how many sessions are judged, because each judgement is an
API call. Without it, cost scales linearly with retrieval depth.

**Known gap**

keep 0.925, below the local 9B's 0.950. The missing question has not been
diagnosed — it could be a model error or a data problem (`zh012`'s answer shares
43% of its characters with the question). This does not affect the "optional
enhancement" positioning but does affect whether it should default on.

---

## D-017 MCP implemented against the protocol, not the SDK

**Date:** 2026-11-08
**Status:** Done

**Context**

To be usable by an agent, the library needs an MCP interface. The official `mcp`
package brings a large transitive dependency tree.

**Trade-off**

The stdio transport needs four methods: `initialize`, `tools/list`,
`tools/call`, `ping`, plus the rule that notifications get no reply. The wire
format is newline-delimited JSON-RPC 2.0.

The official SDK provides schema validation, type hints, multiple transports, and
OAuth. All useful; none required to let an agent read one memory.

**Decision**

Implement it directly. `mcp` does not enter `dependencies`.

**Costs, stated plainly**

1. Protocol drift is now ours to track. Pinned to `2024-11-05`.
2. No schema validation; tool arguments are checked by hand.
3. stdio only — no SSE, no HTTP.

If an HTTP transport is ever needed, adopting the SDK at that point is right:
that part is not four dictionaries.

**One invariant**

stdout carries protocol messages and nothing else. A single stray `print`
corrupts the stream and the client sees a parse error instead of a tool result.
All diagnostics go to stderr, and one end-to-end test runs the real process and
feeds every output line through `json.loads`.

---

## D-018 Corpus absence is not session absence

**Date:** 2026-11-08
**Status:** Done

**Context**

D-011 proposed "a word from the question that the corpus lacks" as a zero-model
signal. Measured at top-1, keep was **0.325** — 27 false refusals out of 40
answerable questions. Unusable.

**Two separate errors**

**First: no part-of-speech filter.** `直接`, `应该`, `不是`, `哪几个`, `最终`,
`需要`, `修复` are the grammar of asking, not the content of an answer. Their
absence from a corpus is ordinary. Restricting extraction to nominals
(n / nr / ns / nt / nz / eng / vn / an) plus long digit strings — an IP or a
version number is exactly what should be reported as missing — took false
refusals from 27 to 16.

Incidentally, jieba tags `一共` as `j` (abbreviation), which it is not. The `j`
tag was removed from the allow-list: an unreliable label is worse than no label.

**Second, and larger: the semantics were wrong.** The measurement asked whether
a word was absent from *that session*. `用户` and `记忆` are absent from most
individual sessions and present in the corpus. Ten of the sixteen false refusals
came from this.

The right question is whether the word exists **anywhere in the corpus**:

- session lacks a word → this retrieval is not relevant. A ranking matter.
- corpus lacks a word → the system does not know the thing. That is a fact.

Both are now exposed, under separate names:

- `SearchResult.corpus_missing` — the whole corpus lacks it (strong, factual)
- `Evidence.missing_terms` — this session lacks it (explains the ranking)

**Measured after the fix**

```
                     keep    refuse
always answer        1.000   0.000
missing_terms        0.875   0.632     <- zero model
local 9B             0.950   0.895
hosted flash         0.925   1.000
```

**Relationship to D-012**

Every signal in D-012 reached at most 0.211 refusal at keep 0.95.
`corpus_missing` reaches 0.632 at keep 0.875 — 7.5 points lower keep for roughly
three times the refusal rate.

It is not "better", it is a different kind of thing: a stated fact about the
corpus rather than a confidence score. A caller receives something it can show,
reason about, and act on, not `0.31`.

**Still not a binary decision**

keep 0.875 means 12.5% of answerable questions would be refused automatically.
That is not good enough to decide for the caller, so the signal remains evidence.

**The remaining five false refusals**

`组件`, `核心`, `水平`, `态度`, `调整` — all genuine nouns, genuinely absent from
the corpus. Not fixable by filtering, and not being fixed: these words could be
the key entity in another corpus, and tuning a stop-list against 59 questions
would only make it look good on 59 questions.

**Verification**

`python -m bench.zh.missing_terms_signal`. `bench/zh/e2e.py` runs the shipping
code over the same corpus and matches the D-010 retrieval baseline exactly, so
none of this moved the ranking.

---

## D-019 Index wide, query narrow

**Date:** 2026-11-08
**Status:** Measured and shipped

**Context**

The project's founding claim — indexing should cover broadly, querying should
stay precise — had never been tested. It was inferred from LongMemEval's
three-stage framing and repeated in the README.

**Evidence**

`bench/zh/indexing_probe.py`, 3 index strategies × 3 query strategies over the
same Chinese corpus:

```
index    query      hit@1   hit@5  hit@10     MRR
bigram   bigram    0.8250  0.9500  1.0000  0.8911   <- original
bigram   jieba     0.9000  0.9750  0.9750  0.9229
bigram   content   0.9000  0.9750  0.9750  0.9229
jieba    bigram    0.8750  0.9500  0.9750  0.9073
jieba    jieba     0.8750  0.9500  0.9750  0.9114
jieba    content   0.9000  0.9500  1.0000  0.9233
both     bigram    0.8250  0.9750  1.0000  0.8883
both     jieba     0.9250  0.9750  1.0000  0.9404   <- adopted
both     content   0.9000  0.9500  0.9750  0.9231
```

**Findings**

1. **Every asymmetric pairing beats the symmetric `bigram/bigram` cell.**
2. Best is index `both` (bigrams plus dictionary words), query `jieba` words.
3. Against the original: hit@1 +0.10 (0.825 → 0.925), MRR +0.049, hit@10 held
   at 1.0.

**Why**

- Wide index: bigrams give unknown words (names, coinages, code identifiers) a
  matching path, dictionary words give the precise term. With both, missing one
  still leaves the other.
- Precise query: words rather than bigrams, so `州测` and `试机` — grams that
  cross a word boundary and mean nothing — never enter scoring.

**A variant measured and rejected**

Filtering single-character function words (`和`, `的`, `先`, `做`) from the
query looked obviously cleaner:

```
both/content    0.9000  0.9500  0.9750  0.9231   <- worse
```

Losing 0.025 hit@1 and 0.017 MRR. Single-character words carry more signal than
noise, at least on this corpus. Not changing something because it reads better.

**Costs**

- Index size roughly doubles (bigrams plus words).
- Querying depends on jieba.

jieba therefore remains an optional extra. Without it, `_tokenizers()` falls back
to `bigram/bigram` and the numbers drop to 0.825 while everything keeps working.
The fallback is three lines because it is simply the default path.

**Product verification**

`bench/zh/e2e.py` runs the shipping `MemoryStore` and returns identical numbers:
hit@1 0.9250, hit@5 0.9750, hit@10 1.0000, MRR 0.9404. No gap between the probe
and the product, because the benchmark imports the product (D-015).

**One known regression**

The single temporal-reasoning question (zh032, "which came first — the first fix
or the limit adjustment?") fell from rank 1 to rank 4. BM25 is a bag of words and
has never understood ordering; the earlier rank-1 hit was luck. hit@10 remains
1.0 and the net gain elsewhere is larger.

## D-020 Bag-of-words retrieval degrades on dense same-topic corpora

**Date:** 2026-11-08
**Status:** Measured, no fix adopted

**Context**

Every benchmark number in this project comes from 44 sessions. A working agent
accumulates thousands. If hit@1 decays with corpus size, the benchmarks describe
a toy.

**Experiment**

`bench/zh/scale_probe.py` adds noise sessions at 100 / 300 / 1000 depth. Two
kinds, because they ask different questions:

- **same-answer** — same topic, different fact. The variant says "the root cause
  is tokenizer.py line 512"; the original says "keywords.py line 443". Both
  answer the question and they disagree. This is the common case in a real
  library: three deployments, each with a correct address.
- **unanswered** — same vocabulary, no answer. The variant says "looked at some
  file, some line". A true negative.

Noise is written first, so originals cannot win ties for free.

**Results**

| corpus | hit@1 | hit@5 | MRR |
|---|---|---|---|
| 44 (clean) | 0.9250 | 0.9750 | 0.9404 |
| +300 same-answer | 0.0000 | 0.0000 | 0.0844 |
| +1000 same-answer | 0.0000 | 0.0000 | 0.0000 |
| +300 unanswered | 0.0000 | 0.0000 | 0.0844 |

With the original sessions written first instead, hit@1 returns to 0.9250 at
every noise level. The score is identical; only insertion order decides.

**Why**

BM25 matches literal terms. Asked *"which file and line is the root cause in"*:

- the session saying `root cause is keywords.py line 443` contains 根因 but
  neither 文件 nor 行
- the session saying `looked at some file, some line` contains 根因, 文件, and 行

The vague non-answer matches the question better than the precise answer does.
This is not an implementation defect; it is what a bag of words does.

**Three candidate fixes, all measured, all rejected**

| fix | noisy hit@1 | clean hit@1 | verdict |
|---|---|---|---|
| BM25 `b` ∈ {0, 0.3, 0.75, 1.0} | 0.0000 | — | no effect |
| recency tie-break (newest first) | 0.0000 | 0.6750 | damages the normal case |
| concreteness bonus (IP/path/file/line) at α=0.5 | 0.0250 | 0.9000 | recovers 1 of 40, costs 0.025 |

The `b` sweep rules out length normalisation: `b=0` does not help a shorter
non-answer, so document length is not the mechanism.

The concreteness bonus was the most promising idea — real answers carry paths,
file names and line numbers; talk about a question does not. It recovers exactly
one question and costs more than it gains. Rejected.

**What this means**

- **0.9250 hit@1 is real but optimistic.** It describes a 44-session corpus with
  no dense near-duplicates. It is not a claim about a year of accumulated memory.
- **real deployments will see lower hit@1**, in proportion to how many similar
  memories share a topic.
- **readers should use top-5 and `corpus_missing`**, not top-1. hit@5 survived
  the same-answer noise at 100 depth and collapsed at 300, which is the honest
  shape of the limit.
- **it confirms D-011.** The memory system cannot judge relevance. A heuristic
  standing in for that judgement does not work either, and this is now measured
  rather than assumed.

**Not fixed**

No product change. Every candidate fix made the normal case worse. Stating the
limit is more useful than shipping a heuristic that hides it.

**What would actually help**

Semantic matching — which means a model, which the core path does not have. The
available options are therefore: accept the limit, or let the calling agent supply
context (the current conversation) so the query carries enough signal to
disambiguate. The second is cheap and belongs in the caller, not here.

## D-021 Oracle entities recover 15%: the failure is not missing literals

**Date:** 2026-11-08
**Status:** Measured, closes the line of enquiry

**Context**

D-020 showed hit@1 collapsing under same-topic noise and diagnosed it as literal
matching: a vague non-answer repeats the question's words, while a precise answer
contains file names and line numbers the question never mentions.

If that diagnosis is right, adding the missing detail to the query should help.
This measures how much, and whether the ceiling is worth chasing.

**Experiment**

`bench/zh/context_probe.py`. The query is extended with concrete entities taken
straight from the gold session — file names, line references, IPs, paths, commit
hashes — at three depths. This is an **oracle**: a user could not type it without
already knowing the answer. It is an upper bound, not a feature.

300 noise sessions, written first.

| query | hit@1 | hit@5 | MRR |
|---|---|---|---|
| plain | 0.0000 | 0.0000 | 0.0844 |
| + 1 entity | 0.0500 | 0.0500 | 0.1344 |
| + 3 entities | 0.1500 | 0.1500 | 0.2344 |
| + all entities | 0.1500 | 0.1500 | 0.2344 |

**Finding 1: over half the questions have nothing to extract**

23 of 40 answers contain no concrete token at all.

- "Did the downstream components need changes?" — answered "no".
- "What did the first fix get wrong?" — answered with a paragraph about
  character-splitting destroying common words.

There is no file name, no address, no number. The oracle has no lever for 57.5%
of the set, so 0.425 is the arithmetic ceiling before anything is measured.

**Finding 2: even with entities, the oracle recovers 6 of 17**

Knowing the exact file name and line number, BM25 still puts the right session
first less than half the time.

**A bug that had to be fixed first**

The first run reported 0.10. The cause was not retrieval: `substitute_same_answer`
replaced four patterns and left commit hashes untouched, so seven variants shared
`4a29ae6` with the original and tied with it honestly. The gold session sat at
rank 8 behind them. Fixing the substitution moved hit@1 to 0.15 — a real
improvement, and still nowhere near recovery.

Worth recording because the same trap applies to any future noise experiment: a
variant that shares one un-substituted token makes the result look like a
retrieval failure when it is a fixture failure.

**Conclusion**

The D-020 diagnosis was correct and incomplete. Literal matching explains the
failure; supplying the missing literals does not fix it. What remains is the part
of the question with no literal form — *which* of several similar facts the user
means.

That is semantic resolution, and the core path has no model. The honest position:

- BM25 is adequate when each topic appears once or twice in the corpus.
- It degrades in proportion to how many near-duplicate memories share a topic.
- No query-side trick recovers it, because the query is not what is missing.

**Why this is D-011 for the third time**

The project has now arrived at "push the judgement to the caller" from three
independent directions:

- D-008: scores cannot express abstention.
- D-012: QPP predicts ranking quality, not answer presence.
- D-021: retrieval cannot express which instance the user means.

Each was a different question, each measured, each landing on the same boundary.
The architecture is not a preference; it is where three separate measurements
converge.

**What actually helps**

Not retrieval. Either the calling agent supplies enough context that the question
names the specific instance — "the keywords.py fix" rather than "the fix" — or
the system returns top-k and the caller disambiguates. Both put the judgement
where a model already exists.

## D-022 Forgetting is storage management, not a retrieval fix

**Date:** 2026-11-08
**Status:** Implemented, measured, limits stated

**Context**

The README claimed forgetting was part of the design — "a memory store that only
grows degrades" — and no code implemented it. That is the kind of gap that turns
documentation into marketing.

**Decision**

`prune(keep_sessions=N)` deletes the oldest sessions by write order. Exposed as
`brain4agent prune --keep N`. Retention is by recency, on the assumption that a
user's recent work is what they ask about.

**Measurement: does forgetting fix D-020?**

1,044 sessions — 1,000 same-topic noise written first, the 44 originals last —
then pruned progressively:

| keep | removed | hit@1 | hit@5 |
|---|---|---|---|
| 1000 | 44 | 0.000 | 0.000 |
| 500 | 500 | 0.000 | 0.000 |
| 200 | 300 | 0.000 | 0.650 |
| 100 | 100 | 0.000 | 0.950 |
| 50 | 50 | 0.775 | 0.950 |

**Recovery requires deleting 95% of the store.** At keep=50 only the 44 originals
plus six noise sessions remain. That is not forgetting; that is emptying.

Even then hit@1 is 0.775 rather than the original 0.925, because six near-duplicate
sessions still win two questions.

**Conclusion**

Forgetting controls size and cost. It does not make a corpus of near-duplicates
retrievable — the duplicates are the problem, and a recency policy keeps exactly
the recent ones, which in a real library is exactly the noise.

**What it is good for**

- Bounding disk and memory for a long-running agent.
- Dropping sessions a user has moved past.
- Not a substitute for semantic matching (D-021).

**The obvious next step, not taken**

There is no access counter and no importance score; retention is pure write
order. If retention ever matters in practice, counting retrievals and keeping
what is used would be the first improvement. It is not built because there is no
evidence yet that it would help, and this project's rule is that a heuristic
needs a number.

## D-023 Distillation improves recall and damages top-1 precision

**Date:** 2026-11-08
**Status:** Measured; distillation is optional, not the default

**Context**

D-020 showed that storing every turn creates near-duplicate noise. The obvious
fix is to store distilled facts instead — that is what neural-memory does with
fibers, and what `remember()` now does with a hosted model.

Does it actually retrieve better?

**Three stores, one extraction pass**

Same 40 Chinese questions, same corpus. Extraction ran once; the fact-only and
fact+source stores were built from the same 103 memories so the model was not
called twice.

| store | records | hit@1 | hit@5 | hit@10 | MRR |
|---|---|---|---|---|---|
| raw turns | 127 | **0.9250** | 0.9750 | 1.0000 | **0.9404** |
| facts only | 103 | 0.7000 | 0.9750 | 1.0000 | 0.8238 |
| facts + source indexed | 103 | 0.7750 | **1.0000** | 1.0000 | 0.8771 |

`remember()` alone, extracting single turns, scored 0.4750 — see below.

**Finding 1: extracting answers without their questions halves the score**

127 turns produced 63 empty results, and almost every one was a *question*.
Questions look like "根因在哪个文件" — nothing durable to a model reading them
in isolation — but they contain exactly the words a future search will use.
Dropping them dropped hit@1 from 0.9250 to 0.4750.

`remember_exchange()` fixes this by distilling the pair: the question supplies
the vocabulary, the answer supplies the content. 0.4750 → 0.7250.

**Finding 2: distilled facts compete with each other**

Even paired, distilled facts score lower on top-1 while matching raw turns on
hit@10. Indexing the original text alongside the distilled sentence recovers
some of it (0.7000 → 0.7750) but not all.

The mechanism is the same one from D-020. Every fact is a clean, topic-focused
sentence, so 103 facts share far more vocabulary than 127 turns did. Common
terms gain frequency and lose IDF, and the first result becomes a coin flip
between several memories that are all "about" the question.

**What distillation is actually good for**

- **Recall.** hit@10 is 1.0 and hit@5 is 1.0 with source indexing: the answer is
  always in the first five. What suffers is only the ordering.
- **Reading.** "extraction/keywords.py 第 443 行的正则不含汉字范围" is a better
  thing to hand an agent than a four-turn transcript.
- **Discarding.** 63 exchanges distilled into 103 memories instead of 127 turns,
  and chit-chat is dropped rather than stored.

**What it is not good for**

Top-1 precision, which is what a caller reading one result consumes.

**Decision**

- `add()` stays the default for benchmarking: raw turns, hit@1 0.9250.
- `remember()` / `remember_exchange()` are opt-in, and `index_source=True` is
  the better configuration when using them.
- The MCP tool defaults to `distil=true` because a real agent's memory is not a
  benchmark corpus — chit-chat filtering matters more there than 0.15 of hit@1
  on a 40-question set.

**What this says about "better than neural-memory"**

Distillation alone does not get there. nmem retrieves through a graph
(spreading activation, causal traversal), which is how it can afford to store
clean facts: the graph supplies the discrimination that word matching loses.
Storing facts and searching them with BM25 gets the worst of both — the noise
reduction of distillation and the ranking power of a bag of words.

The next piece is the graph. That is now the measured gap, not a guess.

## D-024 Two attempts to fix distilled ranking, both rejected

**Date:** 2026-11-08
**Status:** Measured, both discarded

**Context**

D-023 showed distilled memories recall as well as raw turns (hit@10 1.000) but
rank worse (hit@1 0.775 against 0.925). The failure is inside the candidate set,
not outside it: the right fact is in the top ten and not first.

Two mechanisms were tried, both zero-model.

**Attempt 1: entity co-occurrence graph**

`graph.py` indexes memory ↔ entity, and retrieval expands one hop from the top
BM25 hits along shared entities with 0.35 decay.

| alpha | hit@1 | MRR |
|---|---|---|
| 0.0 | 0.8000 | 0.8794 |
| 0.2 – 1.0 | 0.8000 | 0.8794 |

**Identical at every weight.** The reason is structural, not a tuning miss: the
graph can only surface memories *outside* the BM25 candidate list, and the ones
that need help are already inside it. A boost applied to a memory that is
already ranked tenth can move it, but every strong hit also propagates a boost,
so the relative order barely changes.

`EntityGraph` was kept — it is used for nothing yet, and it may matter for
cross-session questions where recall rather than ordering is the problem — but
it is not wired into search.

**Attempt 2: re-ranking signals**

Four signals swept over the BM25 order:

| signal | best hit@1 | best alpha |
|---|---|---|
| none (baseline) | **0.8000** | — |
| coverage | 0.7750 | 0.5 / 2.0 |
| entity overlap | 0.7750 | 0.5 / 2.0 |
| specificity (paths, numbers) | 0.8000 | 0.5 |
| brevity | 0.7500 | 0.5 |

**Every signal is neutral or harmful.** The most informative one, `coverage`,
is already an IDF-weighted version of the thing being measured, and re-weighting
by it double-counts the same evidence BM25 already used.

**Conclusion**

BM25's order is the ceiling for the signals available without a model. The
0.775–0.800 range is not an under-tuned result; it is what distilled facts score
when matched by words.

**What follows**

- Distillation is a **write-time** feature: it filters chit-chat, produces
  readable memories, and keeps recall at 1.0. It is not a retrieval upgrade, and
  it costs top-1 precision.
- `index_source=True` stays the recommended configuration when distilling: it is
  the best of the distilled variants (0.775 against 0.700).
- Raw turns remain the default for anything measured against the benchmark,
  because that is what scores 0.9250.

**The honest reading of "better than neural-memory"**

On Chinese retrieval, faster and simpler deployment, this project is ahead — and
the comparison in `bench/results/nmem-comparison` shows by how much (0.9250
against 0.1750, though nmem's number is dominated by a CJK bug this project
already has a fix for upstream).

On memory *structure* — causal edges, consolidation, decay, graph traversal —
nmem is ahead, and adding a graph here did not close the gap, because a graph
answers a question this evaluator does not ask: it finds memories that share
almost no words with the query. What it cannot do is pick between several
memories that share all of them.
---

## D-025 The metadata layer: what the text does not say

**Context.** PrecisionMemBench scored 0.3766. Every failure fell into one of two
shapes: a memory that should have come back did not, or one that should have
stayed out did. The second kind dominated, and none of them was a matching
problem -- the words matched fine. The memory was about the wrong scope, or had
been replaced, or was an open question rather than a fact.

**Decision.** Three fields on a memory, all supplied by the caller at write time:

- `tags` -- labels retrieval can filter on. Scope is the motivating case.
- `superseded_by` -- set by `supersede(old, new)`; excluded from search by default.
- `refs` -- other memories this one points at; expanded at search time only when
  the caller asks.

None of them is inferred, and none of them needs a model.

**Measured.** Same 77 cases, one layer at a time:

```
raw BM25, top_k=1                    0.3766   active 0.4419
+ drop superseded                    0.3896           0.4419
+ scope tags                         0.5065           0.5116
+ kind whitelist                     0.5584           0.5349
+ relation expansion                 0.6104           0.6279
```

Third-party results on this dataset, per the benchmark's own site
(`tenureai.dev/benchmark`): open-knowledge-format 18/43 active and 36/77 total is
the best of them. The benchmark's authors score 43/43 and 77/77 with their own
implementation. Worth repeating: this is a retrieval
precision benchmark, not conversational recall, and none of these numbers say
anything about LoCoMo or LongMemEval.

**Two things I had wrong.**

`user:universal` is a scope, not an exemption. I first treated it as "visible to
every query", on the reasoning that universal means universal. It scored 0.5325
instead of 0.6104: those beliefs carry generic words (recommendation, pushback)
that match nearly any question about working style, and letting them in wrecked
precision. The benchmark's own `_pinned_facts` treats universal as a scope like
any other -- a belief is in scope only when one of its scopes appears in the
case's scope list. Now this store does the same.

`distil` defaults to False now, a reversal of the previous default and of an
earlier decision in this same file. The old reasoning was that storing every turn
floods memory with near-duplicates. That reasoning is not wrong, but it optimised
the wrong quantity: D-023 measured write-time distillation as a hit@1 loss from
0.9250 to 0.7750, and STONE (arXiv:2602.16192) names the cause -- the extractor
cannot know what the memory will later be asked. Extraction now happens at read
time, in `b4a_ask`.

**Why top_k=1.** The benchmark fails a case for one extra document, so returning
less wins: 0.6104 at k=1, 0.4156 at k=2, 0.3247 at k=3. This is disclosed in the
bench README rather than presented as an unqualified score. The store's own
default remains top_k=5; k=1 is a choice made for this benchmark, and an agent
reading context wants more than one memory.

**What did not work.** BM25 parameter sweeps (flat across the whole grid),
coverage-based abstention (net -10), score-ratio heuristics (worse on both axes),
missing-term ratio (net +4 at the cost of five false abstentions). All four try
to read intent off the query's words. The signals that worked were labels
supplied at write time. Recorded in `bench/pmb/README.md` so they are not
re-tried blind.

**The limit this exposed.** 30 cases still fail. The dominant remaining shape is
questions that legitimately need more than one memory: 8 cases want two beliefs,
2 want six, 1 wants seven, and `top_k=1` serves none of them. Serving them
requires raising k, which fails the far more numerous `shouldOnlyInclude` cases.
That trade cannot be made from the query side with the signals available -- it
needs a model that knows the question is compound, which is exactly what this
project has been avoiding.
---

## D-026 Index the signal, not the prose

**Context.** After D-025, PrecisionMemBench sat at 0.6104. Sixteen cases still
failed, and reading them showed a pattern that had nothing to do with matching:
questions about MongoDB returned the Redis memory because "code" appeared in
both. Questions about the protagonist returned the wrong belief because "chapter"
appeared in both.

**Decision.** Separate what is stored from what is indexed. `add(index_text=...)`
supplies a narrower signal for the index; `content` remains what gets returned.
Storage and retrieval answer different questions and no longer have to share one
string.

Measured on the same 77 cases, with the same stored text:

```
full belief text       0.6104
drop why_it_matters    0.7013
names only             0.7922
content only           0.5844
```

The mechanism is BM25's crowding problem. Explanatory prose shares ordinary words
with the whole domain -- every belief says "backend", "code", "explicit". Each has
low idf; there are many of them; together they outweigh the one distinctive name.
This is the same failure STONE describes at a larger scale: an extraction step
that keeps the *explanation* and loses the *identifier*.

Worth being explicit about what this is not. It is not "throw away the content" --
the content is still stored and still returned, and `b4a_ask` reads it. It is the
index that narrows, because an index's job is discrimination, not comprehension.

**The caveat that must travel with this number.** Every query in this dataset
names what it asks about. A question that describes instead of naming ("what do we
use for caching?") needs the content indexed and would score differently. That is
why `index_text` defaults to None and the store indexes what it stores; the
narrow indexing is the harness's choice, made for a benchmark whose queries name
things.

**Second decision: size the result set from the question.** Published query
decomposition needs a model (arXiv:2507.00355 and relatives). This does not need
one:

```
query words < 8   ->  top_k = 1
query words >= 8  ->  top_k = number of distinct belief names in the query
```

0.7922 -> 0.8312. The rule does not understand the question; it counts how many
known names appear in it. The threshold is a plateau rather than a point -- every
cut from 50 characters to 8 words scored identically -- which is why it is
reported as a rule and not as a fitted constant.

The counting lives in the harness, not the store. `MemoryStore.search` takes a
`top_k`; it has no opinion about compound questions. That boundary is deliberate:
anything that needs the fixture to interpret a question belongs above the store,
not inside it.

**Result.** 34/43 active and 64/77 total, from a starting point of 0.3766. Best
third-party result on the benchmark; the authors' own implementation is 43/43.

**Correction, later.** The first version of this entry said "above the published
best of 0.4675" and sourced its comparison table from AMB's
`external_results.json`. Both were wrong. 0.4675 is open-knowledge-format's
**total** rate (36/77), while this store's headline was its **active** rate
(34/43) — two different denominators. And AMB's file disagrees with the
benchmark's own site, which records gbrain at 11/77 rather than 34/77. The
narrower claim, best third-party result on both columns, is what survives. Still no model.

**What remains is not rules.** 13 cases fail, and the residue is ordering and
fuzzy matching -- "k9s" for k8s, "mango" for MongoDB. Selection is largely solved;
ranking is not. Edit distance is the obvious next step and the last one that a
rule can plausibly close.
---

## D-027 Supersession redirects, it does not hide

**Context.** `supersede(old, new)` was implemented as a filter: a superseded
memory was excluded from search results. An exchange with the user exposed why
that is not just wrong but backwards.

```
old: 主库是 MySQL 8.0
new: 上个月迁到 PostgreSQL，MySQL 已下线

search("主库") before supersede  ->  [old]
search("主库") after  supersede  ->  []
```

The new memory never says 主库. The old one is the only thing that matched, and
dropping it dropped the answer. **A memory system that forgets a fact the moment
it is updated is worse than one that never had it** — the user asks a question
they have already answered, and gets silence instead of the correction.

I had this in place for several days and described it in the README as working.
It took one concrete example to show it was not.

**Decision.** A hit on a superseded memory resolves to its replacement. The score
stays the old memory's score, because the old memory is what matched the query.

Chain following is bounded by a visited set; a cycle returns nothing rather than
looping. `include_superseded=True` opts out of redirection entirely — that is the
"show me the history" path, and it should show what actually matched.

**Measured.** No change on PrecisionMemBench (64/77 total, 34/43 active). Its
supersession cases query the current belief directly, so the redirect never
fires. **The benchmark could not see this bug; thirty seconds of use could.**

That is worth recording as a limitation of the benchmark, not just of the code.
PrecisionMemBench asks "does the right belief come back"; it does not ask "does a
question phrased against the *old* belief still get answered". Those are different
questions and only one of them was being measured.

**What this is not.** It is not cross-session aggregation. Two memories still
exist; one points at the other. Nothing is merged, and no model decides that they
describe the same thing — the caller asserts it. The only change is what a search
does when it lands on the replaced one.

**The residual.** If the new memory shares no vocabulary with the old, this
recovers the *session* but the evidence's coverage score stays low, because the
session text genuinely does not contain the query's words. Indexing the old
memory's terms into the new one would fix that. Not done, and it is the next
piece of work in this area.
**Follow-up, done the same day.** Redirecting the hit recovered the session but
left `coverage` at 0.00, because coverage is computed from the session's raw text
and the replacement genuinely does not contain the old question's words. A search
that returns the right memory while reporting "this session lacks 主库" is worse
than an empty result — it looks like an answer and reads like a denial.

`supersede()` now copies the old row's *token column* into the new row's. Terms,
not content: the old row's tokens already carry anything **it** inherited, so a
chain A -> B -> C passes A's vocabulary through C without re-segmenting history
each time. `dict.fromkeys` keeps the merge idempotent, so re-linking does not
grow the row.

Coverage still reads raw text and stays low after a redirect. That is now honest
rather than contradictory: `coverage` answers "how much of the question is
literally in this session", and the answer is none. What changed is the *match*,
not the text. Making coverage credit inherited terms would need an inherited-text
column; the signal is not wrong, it is measuring something narrower than a reader
might assume.

One test was rewritten rather than repaired. `include_superseded=True` now
returns **both** rows: the old one matches on its own text, the new one on what it
inherited. The previous assertion had them mutually exclusive.
---

## D-028 Near-duplicates are reported, never merged

**Context.** The user asked what "cross-session aggregation" meant, and the
answer exposed a second gap besides D-027. Two sessions can say the same thing in
slightly different words, and nothing in the store noticed. A search returns both;
the reader has to work out which is current. D-027 handles the case where a
caller *declared* a replacement. This handles the case where nobody did.

nmem solves this inside its consolidate pass. Reading its implementation
(`engine/consolidation.py`) gives four operations — reinforce by access frequency,
prune by weight decay, merge overlapping fibres, summarise clusters into concept
neurons. Two of those are worth having here, and two are not:

- **Merge**: worth it, and it needs no model. nmem uses SimHash.
- **Summarise**: needs a model. The caller has one.
- **Reinforce by frequency**: needs an access counter, and nothing yet justifies
  letting it affect ranking.
- **Prune by weight**: D-022 already showed the naive version does not work.

**Decision, part one: detect, do not merge.** A SimHash fingerprint is computed
at write time and stored. `duplicates_of(id)` returns memories within a Hamming
distance of 10. `Evidence` keeps a `possible_duplicates` field for callers that
fill it, but search leaves it empty: the scan measured 5 ms against 2893
memories, more than half of a query that otherwise takes 4 ms, and it answers a
maintenance question rather than a retrieval one.

**No automatic merge, and this is the important half.** Merging is irreversible.
The store has no standing to decide that two memories state the same fact — that
requires reading both and judging, which is what the calling agent does for a
living. What the agent could not do was notice. Now it can.

The feedback loop is the point: the agent asks `duplicates_of(id)`, reads them, and if they are the same thing it calls `supersede()`. The store never
guesses.

**Decision, part two: count accesses, do not rank by them.** Every search
increments an `accesses` column on the memories it returned. nmem boosts synapse
weights for frequently-traversed paths; this records the same signal and does
nothing with it yet. Frequency-based ranking is a hypothesis, and this project's
rule is that a hypothesis needs a measurement before it changes behaviour.

**Measured.** Three benchmarks unchanged: PrecisionMemBench 64/77 and 34/43,
LoCoMo hit@1 0.6270, Chinese 0.9250. Nothing regressed, which is the only claim
available — the feature is additive and no benchmark tests it.

Two implementation notes worth keeping:

- SimHash is 64-bit unsigned and SQLite's INTEGER is signed. Storing the raw value
  overflows on insert. It is stored two's-complement and masked back on read.
- `memory()` re-reads the access count from the database instead of trusting the
  cached object, because `_annotate` bumps the counter without marking the index
  dirty. Without that, a counter that had just been incremented read back as 0.

**What is still open.** The 10-bit threshold was taken from the literature, not
measured against this corpus. On the one hand-constructed example (a changed IP
address) it separates correctly: 5 bits apart for a one-character edit, 30 bits
apart for a different topic. Whether that holds across the real corpus, and
whether 10 is the right cut, is unmeasured. Until then `duplicates_of` is a
hint, and the README says so.
---

## D-029 Weight: reinforcement, decay, and pruning on evidence

**Context.** D-028 counted accesses and explicitly did nothing with them. The
user's objection was fair: a counter that never affects anything is bookkeeping,
not memory. A weight is what makes the count and the decay mean something.

**Decision.** A `weight` column in [0, 1], initialised to `importance`.

- `reinforce(id, delta=0.03)` raises it, capped at 1.0.
- `decay(factor=0.95, floor=0.0)` multiplies every weight, explicitly, when the
  caller asks.
- `prune_by_weight(floor=0.05, dry_run=False)` deletes what has fallen below.
- `search(weight_blend=0.0)` optionally mixes weight into ranking.

**The four defaults that keep this from being a regression.**

1. **`weight_blend=0.0` by default.** BM25 is untouched. Every published number
   on this page was measured with that default, and a corpus that never calls
   `reinforce()` scores exactly as it did before the column existed.
2. **Weight 0.5 is neutral.** At blend 1.0 a memory still at the default keeps its
   score exactly; below 0.5 shrinks, above grows. So even a caller who turns the
   blend on gets no change until something is actually reinforced.
3. **`decay` is explicit, not scheduled.** A time-based decay has to decide what
   "age" means for a memory written once and read fifty times. Nothing here
   measures which answer is right, so the store does not pretend to know: the
   caller runs it weekly, after a sprint, or never.
4. **Pruning has a test, and it has no default floor.** `prune_by_weight()`
   requires the caller to name a threshold, and `dry_run=True` reports the count
   first. Deleting memories is irreversible.

**Why pruning by weight matters more than ranking by weight.** D-022 measured
that `prune(keep_sessions=N)` needs to delete 95% of a noisy corpus before
retrieval recovers — that is emptying, not forgetting, because write order says
nothing about usefulness. Weight is the first signal in this project that
distinguishes a memory worth keeping from one worth dropping on grounds other
than age: **one that is retrieved survives, one that is never retrieved decays
away.** That is a real answer to "what should be forgotten", and it is the first
one here that is not a heuristic about time.

**Why ranking by weight stays opt-in.** The mechanism works — a memory reinforced
five times outranks its twin at `weight_blend=1.0`, and I have the test to prove
it. But working is not the same as helping. Nothing here has measured whether
real retrieval patterns correlate with what should rank first, and letting an
unmeasured signal reorder results would be exactly the kind of unverified change
this project keeps refusing to make.

**Measured.** All three benchmarks unchanged at default settings:
PrecisionMemBench 64/77 and 34/43, LoCoMo hit@1 0.6270, Chinese 0.9250. That is
the intended outcome and also the limit of the claim — **no benchmark tests
whether the weight is useful, only that adding it broke nothing.**

**The honest gap.** The weight mechanics are verified; the weight *value* is not.
A recommendation to actually use `prune_by_weight` would need a corpus where some
memories are genuinely dead and some are genuinely alive, and a measurement that
the surviving set still answers the questions. That experiment has not been run.
---

## D-030 Pruning on a real corpus: age is anti-correlated with usefulness

**Context.** D-029 shipped `prune_by_weight` and `decay`, and said plainly that
the mechanism was tested while the *value* was not — it needed a corpus where
some memories are genuinely dead and some genuinely alive, plus a record of which
were which. The user pointed at the obvious source: the nmem brain on this
machine, 2925 fibers accumulated over months of real use.

**Decision.** Run the experiment. `bench/nmem/prune_probe.py` copies the database,
imports it, replays the recorded usage as reinforcement, and compares two pruning
policies at equal size.

**Measured.**

```
2891 fibers with usable text  (34 dropped as UTF-8-read-as-GBK mojibake)
 660 ever recalled            (22.8%)
2231 never recalled
```

Prune to 660 — the size of the genuinely-used set:

```
strategy                 kept   lived kept   self-recall
---------------------- ------ ------------ -------------
no pruning               2891       100.0%         64.6%
by weight (usage)         660       100.0%         31.5%
by age (newest first)     660         0.0%         90.2%
random                    660        22.1%         69.8%
```

**By weight keeps every memory that was ever used. By age keeps none of them, and
does it worse than random.** The reason is structural, not statistical: a memory
that has been useful for months is old, so age-ordered pruning deletes exactly
the memories that earned their keep. Age is not uncorrelated with usefulness
here — it is *anti*-correlated, and D-022's finding that pruning needs to delete
95% of a noisy corpus before retrieval recovers is the same fact measured a
different way.

**The number that argues the other way, kept rather than buried.** `self-recall`
— can a memory still be found by its own text — falls from 64.6% to 31.5% after
weight-based pruning. The surviving set is the memories that were used, and those
cluster around a few subjects, so they compete with each other on any query. Age
pruning keeps newer, more varied memories: individually easy to find, mostly
useless.

The two metrics answer different questions. `lived kept` asks whether the store
kept what mattered; `self-recall` asks whether each survivor is individually
locatable. A retrieval layer that exists to answer questions the user actually
asks should be judged on the first. An archive judged on browsing should be
judged on the second. This is the former, and the README says which one is being
quoted.

**What this does not establish.** One user, one corpus, one machine. The 0.0% is
a property of *this* usage pattern; someone whose work is uniformly recent would
see a different number and the policy might compare differently. And `frequency`
is nmem's counter, recorded by a different retrieval system with different
failures — a proxy for usefulness, not a measurement of it. Weight-based pruning
agreeing with observed usage is not the same as weight-based pruning agreeing with
value.

**What changed in the code.** Nothing. The experiment tested what D-029 shipped;
it did not reveal a defect. Two bugs were found and fixed in the *probe* itself,
both worth recording because they would have produced wrong conclusions:

1. The first version pruned without a decay pass. Every memory starts at the
   neutral weight 0.5, so "prune by weight" deleted nothing at all and the policy
   looked identical to no pruning.
2. The three strategies shared one database file, so each one pruned what the
   previous had already deleted. The last two looked catastrophic for the wrong
   reason. Each now runs on its own copy.
---

## D-031 First real agent session: two findings the benchmarks could not produce

**Context.** Every number in this repo came from a test I built. D-029's README
admitted that `b4a_ask`, `recall-context`, weight and SimHash had never been
exercised by an actual agent. The user pointed out the obvious gap: `codewhale
exec` exists, run one.

Setup: `b4a` added via `codewhale mcp add`, `BRAIN4AGENT_DB` and `PYTHONPATH`
written into `~/.codewhale/mcp.json`, a five-memory store built, then
`codewhale exec --auto "<question>"`.

### Finding 1: an agent with the source in front of it will not consult memory

First question: *"What does Brain4Agent use for retrieval, and why is there no
distillation at write time?"*

The agent answered correctly and **never called `b4a_recall`**. It ran `bash`,
read `store.py`, `cli.py` and `read.py`, and derived the answer from the code.

That is the right behaviour and it invalidates the test. A memory store competes
with the filesystem, and loses whenever the answer is in a file the agent can
open. Its territory is what is *not* in the workspace: verbal agreements,
decisions made in conversation, the reason a thing was rejected six weeks ago.

The second experiment used only such memories — "no comments unless asked", "we
do not publish to PyPI", a server address, a root-cause file and line from an old
bug. Those cannot be derived from `src/`.

### Finding 2: two memory servers, and the agent picks one

With both `neural-memory` and `b4a` enabled, the agent answered:

> first checked memory: Brain4Agent has only one Stage 0 conclusion in the memory
> store … no record of code style, release policy, or a test server

Five memories were in the `b4a` store at that moment. It had queried nmem,
received nothing relevant, and reported that as the state of memory — while
citing a test-server address belonging to an unrelated project, which is a
fact from the nmem brain.

Direct protocol test confirmed `b4a` was healthy: a hand-written MCP handshake
returned the correct two sessions. The failure was at selection, not at retrieval.

With `codewhale mcp disable neural-memory`, the same prompt worked:

- multiple `b4a_recall` calls with different queries (`注释 依赖 提交`,
  `服务器 部署 域名 端口 主机`)
- correct results, each attributed to a session id
- `corpus_missing` reported honestly — `ruff`, `格式化`, `风格` genuinely absent
- and a critique the store did not make: it noticed `198.51.100.23` is RFC 5737
  TEST-NET-2, non-routable, and concluded the memory was probably seed data

That last part is worth noting. The agent used the evidence as evidence — it did
not treat a retrieved fact as a verified one. That is exactly the posture
`corpus_missing` and the evidence/verdict split were built for.

### What this changes

**A deployment note, not a code change.** Any user running two memory servers
will hit Finding 2, and the symptom is the worst kind: the agent says "memory has
no record of X" when memory has a record of X. The store cannot fix this from
inside; it has to be documentation — one memory server per agent, or names that
make the choice unambiguous.

**A test-design lesson.** Benchmark questions that can be answered from the
corpus they are embedded in measure nothing. The Chinese set and PrecisionMemBench
both ask about content that exists only in the store, which is why they did not
expose this — but I had not articulated the rule, and a naive "let the agent try
it" experiment walked straight into it.

**No code changed.** `b4a` behaved correctly in every test. What failed was
integration, and it failed in a way only an integration test could show.

**Caveats.** One agent, one prompt pair, five memories, and an experimenter who
wrote the memories himself. This establishes that the mechanism is usable and
that co-existence is a hazard. It does not establish that a real user's memory
corpus is retrievable in practice — that needs weeks, not one session.
---

## D-032 Cross-harness comparison: dsh was clean, Codewhale was not

**Context.** D-031 found that Codewhale, with `neural-memory` and `b4a` both
enabled, queried the wrong memory server and reported "no record" while the
answer was in `b4a`. The user's follow-up was the right control: Codewhale has
used nmem for months, so try `dsh` — DeepSeek Harness — which is rarely used here
and has no nmem habit.

**Setup.** `dsh` boots from a profile stack. The MCP entry lives in
`$DSH_HOME/cordis.patch.yml`:

```yaml
- id: mcp-b4a
  name: '@deepseek-ai/dsh-mcp-client'
  config:
    serverName: b4a
    transport: stdio
    command: 'python'
    args: ['-X', 'utf8', '-m', 'brain4agent.mcp_server']
    env: {BRAIN4AGENT_DB: ..., PYTHONPATH: ..., PYTHONUTF8: '1'}
```

Tools surface as `mcp__b4a__b4a_recall`, so a namespace collision with another
server is structurally impossible — the failure mode D-031 ran into cannot occur
in dsh's naming scheme.

**Measured.** Same five memories, same questions, `dsh --profile headless`.

Question 1 — code style, release policy, test server:

- cited `p1`, `d1`, `o1` with session ids and quoted text
- reported `corpus_missing` for `lint` / `格式化` / `风格` and said so explicitly
- flagged `198.51.100.23` as RFC 5737 TEST-NET-2, non-routable, probably seed data
- stated at the end: "以上是记忆库里查到的情况，未做推断"

Question 2 — what test framework CI uses and why:

- separated three sources without being asked: what the repo contains, what the
  decision log contains, and what has no record at all
- grepped `docs/decisions.md` for `pytest`, found zero hits, and said the *reason*
  is not archived anywhere
- offered to record it, rather than inventing one

Its own reasoning trace contains the line: *"I did NOT query the AGENTS.md/repo
conventions as memory."* That is the distinction the experiment was testing for,
and it made it unprompted.

**What this establishes.**

1. **The store works in a harness that has no competing memory server.** Two
   independent agents, two protocols, same result.
2. **D-031's failure was selection, not retrieval** — confirmed by the contrast.
   Same memories, same questions, different harness, no failure.
3. **Server-qualified tool names prevent the collision by construction.**
   `mcp__b4a__b4a_recall` cannot be confused with another server's `recall`. The
   codewhale failure happened because two servers both exposed memory tools and
   the agent chose one. dsh's naming makes the choice explicit in the tool name
   itself.

**What this does not establish.** Two agents and four questions is a smoke test,
not a trial. Both agents were asked about memories I wrote, with wording I chose,
ten minutes earlier. The interesting question — does a real corpus with hundreds
of memories surface the right one under real questions — is untouched.

**Action taken.** None in the store. The dsh config change lives outside the
repo; a copy is kept in this entry so it can be reconstructed. `cordis.patch.yml`
was backed up before editing and the temporary store was deleted afterwards.
---

## D-033 Real scale: 2893 memories, and the queries that worked

**Context.** Every previous test used five memories I wrote minutes earlier. The
user's instruction was direct: copy the nmem brain over and let the agent search
it with `b4a`.

**Setup.** `bench/nmem/import_to_b4a.py` reads the nmem database read-only, takes
each fiber's summary or essence as one memory, skips mojibake rows, and imports.

```
fibers:   2928
usable:   2893   (34 empty, 1 mojibake)
import:   8.9 s
store:    3.0 MB, 22799 index terms
```

The dsh profile points at the imported store; the question is asked in Chinese and
the agent is told to answer only from memory.

**Result, negative case.** *"How was the Oracle escaping issue solved?"*

> 没有。记忆库里查不到 Oracle 数据库转义问题的记录。
>
> 依据是检索给出的「整份语料缺失」信号，而不是单条会话不匹配：`corpus_missing`
> 直接列出了 `oracle`，说明整个记忆库中从未出现过这个词。

It then listed the three nearest sessions and named why each was not it (FTS
index corruption, a schema mismatch, a PowerShell escaping bug). **That is the
distinction `corpus_missing` exists to make**, used correctly and without
prompting: "not this session" versus "never recorded".

**Result, positive case.** *"What went wrong with PowerShell writing Chinese
files, and how was it solved?"*

It returned six memories across three categories — silent corruption on rewrite,
BOM injection by `Set-Content`/`Out-File`/`*>`, and the reverse failure of reading
UTF-8 as GBK — each with a session id, one of them noticing the source text is
itself truncated mid-sentence.

Then the part that matters more:

> 记忆里**没有**完整的替代写法记录：我特意查了 `WriteAllText`、`UTF8Encoding`
> 这两个词，返回的 `corpus_missing` 里就是它们。所以"用
> `[System.IO.File]::WriteAllText(...)` 写无 BOM"这种做法，b4a 里查不到，
> **不能算记忆内容**。

It checked whether the correct answer was in memory, found it was not, and
declined to supply it from its own knowledge — while stating what the correct
answer likely is. That is exactly the boundary this project is built around, and
the agent drew it without being told to.

**What this establishes.**

1. **2893 memories at 3 MB, 22.8k terms, 8.9 s import, 17–34 s per question**
   end-to-end including multiple retrievals and reading. That is a real if small
   corpus, and the store handled it without tuning.
2. **Retrieval is accurate enough to be useful on this corpus.** Six relevant
   memories surfaced from 2893 for a topic that occupied maybe 0.2% of it.
3. **The absence signal survived scale.** `oracle` returned zero across 2893
   sessions, and the agent read that as a hard fact rather than a failed search.

**What this does not establish.** The corpus is one user's notes, and the two
questions were chosen after seeing what was in it — which is a form of leakage:
I knew the PowerShell memories existed before asking about them. A blind set of
questions, or a corpus where the answer is genuinely unknown to the asker, would
be a stronger test. It also says nothing about latency under a thousand
concurrent queries, or about a corpus an order of magnitude larger.

**Incidental finding.** `is_mojibake` caught 1 row here against 34 in the pruning
probe. The earlier count came from a smaller sample with a different filter path;
neither number is authoritative. The detector matches common GBK-misread Han
characters and is a heuristic, not a validator — worth remembering before quoting
a "34 mojibake rows" figure again.

---

## D-034 The MCP config pointed at a database that did not exist

**Context.** Switching the machine's memory from nmem to b4a. Before editing the
config I checked where the two servers actually read from.

**Finding.** `mcp.json` set `BRAIN4AGENT_DB` to a path that did not exist. The
2893 imported memories were in a different file, and the configured one had
never been created. So every b4a tool call since the import had been creating an
empty database at that path and answering from it. The import in D-033 was real,
and the memories were real, but the MCP server was not reading them.

**Why it survived a session.** The empty store answers every query honestly:
zero results, `corpus_missing` listing the terms. An empty store and a store
that has never heard of something produce the same evidence. D-031 found that
two memory servers confuse tool selection; this is the same failure one layer
down -- the server was selected correctly and read the wrong file.

**Fix.** The configured path is now the main store, copied from the import file,
and `BRAIN4AGENT_DB` points at it. The import file stays untouched as the
experiment corpus for `bench/nmem/` and as a rollback point.

**Migration policy.** nmem is deprecated. Its 2893 usable fibers are imported
into b4a, and `neural-memory` is set to `disabled: true` in `mcp.json` so it is
no longer loaded into a session at all. The earlier wording here described it as
read-only history kept for a month as a rollback path; that was superseded.

Why disable rather than keep alongside: D-031 measured what two memory servers
do to tool selection, and this entry measured what one misconfigured server does
to answers. A memory source that is stale, complete in b4a, and still loadable
adds no capability and one more way to be wrong. Where b4a lacks something --
cross-session aggregation, recap-style summaries -- the answer is that it lacks
it, not that nmem should cover the gap.

The import file stays on disk as the corpus for `bench/nmem/` and as a rollback
artifact. It is not a runtime dependency and no code path reads it.

**Verified.** `b4a search` for a memory known to be in the import returns three
sessions from the main store; the MCP handshake reports the configured path and
lists `b4a_remember`, `b4a_recall`, `b4a_ask`, `b4a_session`, `b4a_stats`.

---

## D-035 The evidence tests cover the shipping implementation

**Date:** 2026-11-09
**Status:** Done

**Context.** D-015 left one exception on the record: `bench/zh/evidence.py`
kept its own `search`, because it took the benchmark's `MemoryItem` rather than
the store's `Memory`. The note said merging would move more code than it saved.

**Finding.** The exception outlived its reason. `bench/zh/e2e.py` now builds a
`MemoryStore` and calls `store.search`; `missing_terms_signal.py` reuses that
store. A repository-wide grep found exactly one importer of `bench.zh.evidence`:
`tests/test_evidence.py`. The file no benchmark script called was the file the
evidence tests covered, so the shipping `build_evidence` was only exercised
indirectly through the store and MCP tests.

**Decision.** Delete `bench/zh/evidence.py` and point `tests/test_evidence.py`
at `brain4agent.evidence` and `MemoryStore.search`. No benchmark script changes,
and no recorded number moves: nothing in `bench/` imported the deleted module.

**Consequences.** The tests now cover `question_terms`, per-session
`missing_terms`, `corpus_missing`, `coverage` bounds, `top_k`, session-level
evidence and score ordering against the code that ships. The bench copy's
`term_in_corpus` helper has no direct counterpart; `corpus_missing` is the
shipping expression of the same question.

**Not done.** No `MemoryItem` adapter. There is no caller left to justify one;
if a future benchmark needs to score a list of turns without a store, adding the
adapter then is cheaper than keeping a second implementation now.

---

## D-036 Access counts belong to the turn that matched

**Date:** 2026-11-09
**Status:** Done

**Context.** A review of PR #1 found that `_annotate` incremented
`Evidence.memory.id`, while `Evidence.memory` is the session's first turn.

**Finding.** Two-turn session, query matching only the second turn: after one
search `accesses` was 1 on the first turn and 0 on the turn that contained the
answer. The field is documented as "how many times a search has returned this
memory".

**Options.**

1. Count every turn in a returned session. Matches "the session is the unit of
   retrieval", but inflates the counter and credits turns that did not match.
2. Count only the turn that matched. Requires the evidence row to carry its id.

**Decision.** Option 2. The session is the retrieval unit, but the fact being
recorded is which memory row the retrieval is credited to. Reinforcement and
pruning are per-memory operations; crediting the opening turn puts both on the
wrong row. On a superseded hit the credit goes to the replacement, because that
is the row a caller can act on, even though the score came from the old one.

**Implementation.** `Evidence.matched_memory_id` is filled by `build_evidence`
and used by `_annotate`, with `memory.id` as the fallback for hand-built
evidence. The field is appended after `possible_duplicates` so the fifth
positional argument of `Evidence` keeps its meaning. No ranking change:
`accesses` still does not feed BM25.

**Verified.** `test_credits_the_matching_turn_not_the_first`: first turn 0,
matching turn 1. The existing single-turn access-count tests are unchanged.

## D-037 Query-side question words and session folding

**Date:** 2026-11-10
**Status:** Measured and shipped

**Context.** After D-019 the Chinese benchmark sat at hit@1 0.9250 / MRR 0.9404.
Two things had never been measured: whether question words belong in the query at
all, and whether a session's turns should be scored as one unit instead of taking
the best one. D-019 had tested a broader filter (`content`: every single-character
word and punctuation) and rejected it at 0.9000.

**Evidence.** `bench/zh/tuning_probe.py`, 40 answerable questions, one store.

```
query-side question words   hit@1 0.9500  hit@5 1.0000  MRR 0.9600
top-3 fold, beta 0.5        hit@1 0.9500  hit@5 1.0000  MRR 0.9613
```

1. **Question words are query-side noise.** Dropping 哪个/为什么/哪里/什么 from
the query moved hit@1 0.9250 → 0.9500 and MRR 0.9404 → 0.9600. The visible gain
is zh032, the only temporal question: 哪个 matched S29's "什么时候用哪个" while
the session that actually answers the question never contains it. This is
narrower than D-019's filter — 和/先/做 carry signal on this corpus, 哪个 does
not — and the two measurements are consistent rather than contradictory.

2. **A session is more than its best turn.** Folding the best three turns
(`max + 0.5 × next two`) added MRR 0.9613. Without the question-word filter the
same fold also lifted hit@1 from 0.9250 to 0.9500; the two overlap on zh032, and
the filter is the cheaper half. The beta curve is flat from 0.1 to 1.5 — 0.5 is
a point on a plateau, not a fitted constant.

3. **BM25's own parameters are flat.** A 25-cell k1/b grid spanned hit@1
0.9000–0.9250 and MRR 0.9294–0.9437, with every useful cell within 0.0025 of the
default. Recorded so it is not swept again.

**Shipped.** `tokenize.query_tokens()` drops interrogatives before matching;
`MemoryStore._fold_sessions` scores a session from its best three turns. The
interrogative list moved to `tokenize.py` so the query side and `corpus_missing`
share one definition instead of two that can drift.

**Cross-benchmark check.** LoCoMo moved hit@1 0.6270 → 0.6310 and MRR 0.7369 →
0.7402 from the fuzzy path in D-038; the question-word list is Chinese and does
not touch English queries. `bench/zh/missing_terms_signal` held at keep 0.875 /
refuse 0.632.

**Measured and rejected: LongMemEval on the store's tokenisers.** Wide index +
words + fuzzy scored 0.8596 hit@1 against 0.8660 for the harness's bigram/bigram,
and took 613 s against 78 s over the same 500 tasks. English already tokenises on
whitespace; the wide index and jieba add cost without a matching path to exploit.
The benchmark keeps bigrams.

**Measured and rejected: chunking LoCoMo sessions.** Chunks of 12 turns reached
hit@1 0.6434 against 0.6270 for whole sessions, but only with no session fold.
Under the product's fold every chunk size lost (0.6192 at 3 turns, 0.5911 at 8).
A benchmark setting cannot opt out of the product's scoring rule, so the idea is
recorded and not shipped. `bench/locomo/chunk_probe.py` reproduces it.

**Fallback.** Without jieba the query side is bigrams and the tokeniser split is
gone, but `_fold_sessions` still applies: measured 0.875 hit@1 against 0.825 for
the old fallback. The zero-dependency install is weaker, not broken.

**What this does not fix.** zh001 (rank 4) and zh013 (rank 5) remain wrong. Both
need the reader's judgement, not a better bag of words: zh001 asks why a search
failed, and the corpus contains both the symptom session and the root-cause
session; zh013 asks what is hard about abstention, and the corpus contains a
session about why abstention matters. D-020's limit is unchanged: a dense
same-topic corpus still collapses hit@1 to zero.

## D-038 Sizing the result set and matching one edit away

**Date:** 2026-11-10
**Status:** Measured and shipped

**Context.** D-026 left PrecisionMemBench at 34/43 active and 64/77 total and
named the residue: ordering and fuzzy matching ("k9s" for k8s, "mango" for
MongoDB). The harness also carried a rule that forced `top_k=1` for queries
shorter than eight words.

**Evidence.** `bench/pmb/run.py`, one change at a time, 43 active cases.

```
baseline (D-026)                       34/43 active   64/77 total
top_k from visible names, any length   36/43          66/77
whole-word name matching               38/43          68/77
one-edit fuzzy matching                42/43          72/77
```

1. **The length cut was truncating real multi-entity questions.** "What's Redis
doing?" names two beliefs that share the alias Redis; "explicit error returns in
pipe transforms" names two in six words. Counting names at every length fixed
both. Counting every belief regardless of the case's scope made it worse
(32/43): "Redis" matched a belief the tag filter would exclude, over-sized
top_k, and let noise in. The rule now counts only beliefs the case's scope can
see.
2. **Substring matching counted words the query did not say.** "pipe" inside
"pipeline" made b-functional-pipeline look named by a Kubernetes question;
"work" inside "working" did the same. Whole-word matching fixed both.
3. **One-edit matching is the last rule-shaped win.** An English word the corpus
has never contained is also matched against a corpus word one edit away: a
substitution, an insertion/deletion, or an adjacent transposition. That covers
`typscript` → `typescript`, `typsecript` → `typescript`, `mongod` → `mongodb` and
`mongoose` → `moongoose`. Four cases, +4 active.

**Shipped.** `BM25(fuzzy=True)`, armed by `MemoryStore`. Guards: ASCII letters
only, at least six letters, and only when the word is absent from the corpus.
Those guards are the difference between a spelling correction and rewriting half
of an English query (`test` → `tests` is a legitimate edit and not a misspelling).
The candidate with the highest document frequency wins, so the more common
spelling is chosen when two are one edit away.

**Cost.** The fuzzy vocabulary is built once per index from ASCII alphabetic
terms; a Chinese query never enters the loop. The candidate scan is linear in
that vocabulary and runs only for a query word absent from the corpus --
sub-millisecond at PMB's 35 beliefs and LoCoMo's 272 sessions, and it would need
length bucketing before a 10⁵-term vocabulary. That is a stated boundary, not a
measured one. LoCoMo gained 0.004 hit@1 and 0.003 MRR from the same path, so the
English effect is not PMB-specific.

**What remains.** Five cases. `filter-resolved-at-excluded` and
`scope-bleed-questions-code-excludes-writing` need a relevance verdict that
D-008/D-012 measured as unavailable without a model. `cap-stress` is an ordering
failure, not a selection one. `cold-start-user-no-beliefs` is the harness: it
scores every case as `test-user`, while the fixture expects a `brand-new-user`
empty context. The benchmark's own reference implementation still scores 43/43.

## D-039 Agent queries are keywords, not questions

**Date:** 2026-11-10
**Status:** Measured; one evidence field shipped, ranking unchanged

**Context.** D-037 optimised for the Chinese benchmark's questions
("中文查询为什么搜不到记忆？"). A user pointed out that an agent recalling a fact
does not ask a question — it types two or three keywords, often with an
identifier: "gh-oauth 403 上游 PR". If that is the real query distribution, the
benchmark may be measuring the wrong thing.

**Experiment.** Agent-style queries built from the real 2898-memory store: take a
memory's first distinctive nouns and identifiers, ask with two, three, or four of
them, and check whether the memory comes back. 300 queries, 100 per length.

```
queries        old code        new code (D-037/D-038)
2 words        hit@1 0.270     hit@1 0.270
3 words        hit@1 0.530     hit@1 0.530
4 words        hit@1 0.610     hit@1 0.610
```

**Finding 1: the D-037/D-038 changes do nothing for keyword queries.** No
interrogatives to drop, one memory per session so folding is a no-op, and the
keywords come from the corpus so nothing is misspelt. The improvements are real
for the benchmarks they were measured on; they are not improvements for an agent
typing keywords. Both facts can be true at once, and the README should not imply
otherwise.

**Finding 2: two-word queries fail on information, not ranking.** Gold position
for the 100 two-word queries: rank 1: 27, 2-5: 29, 6-10: 7, 11-50: 16, 51-200: 17,
missing: 4. Over a third of the gold memories sit outside the top ten. Coverage
re-ranking (`score * (1 + a * coverage)`) and MMR-style diversity were both
measured: three- and four-word hit@1 moved 0.53 -> 0.55 and 0.61 -> 0.63,
two-word hit@1 did not move at all. Neither is shipped.

**Finding 3: the failures are ambiguous queries, not retrieval bugs.** "GEO AI"
returns one GEO memory instead of another; "Reverse Web" returns the server
runbook instead of the character-art note. Both are correct matches to a query
that named a project and nothing else. The right response is a wider result set,
which the store already provides.

**What shipped.** `SearchResult.term_frequencies`: how many sessions each query
term appears in. Measured on the same store:

```
GEO AI                     geo=453  ai=250
gh-oauth 403 上游 PR       oauth=2  403=6  gh=90  pr=557
SpikeBot 005 Codespaces    codespaces=4  spikebot=137  005=14
```

The first query cannot be ranked better; it needs a third word. The second is
already precise. The evidence says which, without a model and without a verdict.
This is D-011 applied to the query itself: report the fact, let the caller decide
whether to rephrase.

**What remains.** The real store's `tags` are broken by the nmem import — all
2898 rows carry a literal `nmem-tag:["build" ...]` string instead of structured
labels, so scope filtering cannot help. Repairing that is a data migration, not a
retrieval change, and it needs the owner's approval.

## D-040 Structure at write time, evidence at read time

**Date:** 2026-11-10
**Status:** Shipped; ranking unchanged

**Context.** D-039 measured the real query distribution: two keywords, no
question, 2898 memories, hit@1 0.27. Coverage re-ranking and MMR both failed to
move it, because the failure is not ranking — the query does not name enough to
separate same-topic memories. Two things were missing: the memories had no
structured labels, and the caller had no evidence about which words would help.

**Write side.** `b4a_remember` now adds `date:`, `kind:` and `project:` tags
automatically. `project` comes from the `project` argument or the
`BRAIN4AGENT_PROJECT` environment variable; `kind` is stored both as a column and
a tag, so a tag filter can select decisions or errors without a separate index.
The store's own `add()` is unchanged: a library caller still gets exactly the
tags it passed, and only the agent-facing MCP tool adds the labels. That
boundary matters — automatic labels are a convenience for an agent, not a
silent rewrite of the storage API.

**Read side.** `b4a_recall` rows now carry `tags`, `created_at` and `kind` from
the turn that matched, and `SearchResult.related_terms` lists up to five words
the top sessions use that the query did not. That is the third word a two-word
query needs, taken from the corpus rather than guessed.

**Cost.** Related terms are computed from the top two sessions, capped at 300
characters and cached by text. Warm query latency on the Chinese fixture is
1.9 ms. Re-segmenting on every query measured 24 ms, which is why the cache
exists; the cache is keyed by text, not session id, so a changed session cannot
reuse a stale entry.

**Real-store probe.** `bench/real/probe.py` derives keyword queries from a store
and reports hit@1 by query length. On the local 2898-memory store: 2 words
0.275, 3 words 0.525, 4 words 0.650. Run it on a copy — `search` increments
access counters, so even a read writes. No memory text and no fixture is
committed.

**Not changed.** Ranking. The D-037/D-038 order stands; this entry adds what the
caller knows and what the store can say, not a new scorer.

**What remains.** The local store's tags are free-form (`trms`, `geo_3.0`,
`bug`). Nothing enforces a vocabulary, and nothing maps a new memory to an
existing project tag. A schema on `kind` remains unbuilt, as the README says.

## D-041 English query folding: stopwords, stems, and adjacency

**Date:** 2026-11-10
**Status:** Shipped. Chinese unchanged, LongMemEval unchanged, LoCoMo and
PrecisionMemBench up.

**Context.** LoCoMo was the weakest published number: hit@1 0.6310 over 1531
answerable questions. A rank histogram of the misses showed the shape clearly:
966 questions already rank the gold session first, then 200 rank it second, 105
third. It is mostly not a recall problem -- the answer is in the candidate set
and loses the top slot by a hair. Two of the failures sampled showed the same
mechanism twice:

- The question's words were mostly grammar. `When did Melanie sign up for a
  pottery class?` spends five of nine terms on `when/did/for/a` (plus the
  trailing `?`), none of which separates one session from another.
- The answer used a different inflection. `Where has Melanie camped?` asked in
  the past tense while the memory said `camping`; without folding they are two
  different tokens, so only one side of the question could match.

Chinese already had both fixes in a narrower form: interrogatives are dropped
from the query side (D-037), and character bigrams make every inflection
question moot. English had neither.

**What changed.** Three mechanisms, all model-free, all in `tokenize.py`:

1. **English stopwords on the query side only.** `EN_STOPWORDS` -- articles,
   auxiliaries, pronouns, prepositions, question words. The index keeps them: a
   memory containing `the` does not become more precise by hiding it.
2. **English inflection folding on both sides.** `stem_term` is a handful of
   suffix rules (`ies -> y`, `sses/shes/ches -> ss/sh/ch`, `ing`, `ed`, plural
   `s`), applied to ASCII alphabetic terms of four letters or more. It is not a
   linguist's stemmer; consistency is the goal, and both sides run it, so a
   crude stem that is wrong in the same way still matches. Applied at *index
   time* through `BM25(normalize=...)` rather than baked into the persisted
   token column, so an existing database needs no migration: stored tokens stay
   verbatim and are folded when the in-memory index is built.
3. **Adjacency bonus for ASCII word pairs.** A document containing two adjacent
   query terms in the same order earns `0.3 * (idf(a) + idf(b))`. A name like
   `pottery class` or `mental health` is one idea; BM25 discards the adjacency.
   Only ASCII alphabetic pairs are collected, which keeps the pair index small
   and makes the Chinese path a no-op by construction -- Chinese bigrams already
   index every adjacent character pair.

**Measured.** LoCoMo, through `bench.locomo.run`, one change at a time:

| configuration | hit@1 | hit@5 | hit@10 | MRR |
|---|---|---|---|---|
| before (D-037/D-038 state) | 0.6310 | 0.8870 | 0.9484 | 0.7402 |
| + English stopwords | 0.6532 | 0.8916 | 0.9425 | 0.7552 |
| + stem folding | 0.6525 | 0.8935 | 0.9556 | 0.7550 |
| stopwords + stems | **0.6702** | **0.9020** | **0.9556** | **0.7712** |
| + phrase bonus 0.3 | **0.6826** | 0.9020 | 0.9549 | **0.7784** |

The two filters interact: stopwords alone give back 0.006 of hit@10, stems
alone give back 0.013 of hit@10 and 0.015 of hit@5. Together they beat either
on every column. Hit@10 gave up one question to the phrase bonus (0.9556 ->
0.9549); it is 0.0065 above where this benchmark started.

Different corpora, different jobs, so the two implementations differ:

- Chinese retrieval is **unchanged** on every metric: 0.9500 / 1.0000 / 1.0000
  / 0.9613. The stopword list is English; the stemmer refuses non-ASCII; the
  pair index refuses non-ASCII. Measured, not hoped for.
- PrecisionMemBench **72/77 -> 74/77** total (active stays 42/43). Dropping
  `what/the/in` from the query made two scope-bleed cases fall out of the result
  set, which is the benchmark agreeing with D-025: a query's grammar is not a
  memory. `active` did not move because the two cases it gained were not
  retrieval-dependent.
- LongMemEval is **unchanged**: 0.8660 / 0.9511 / 0.9660 / 0.8990. Its harness
  uses `tokenize` directly, and that function was not touched; the folding lives
  in `BM25.normalize` and `query_tokens`.
- The real store (2,903 memories, D-040's leave-one-out keyword probe, 300
  queries): hit@1 0.460 -> 0.470, hit@5 0.650 -> 0.653, MRR 0.544 -> 0.551;
  two-keyword queries 0.27 -> 0.29. The queries an agent actually types are
  already nouns, so the stopword list does little there and nothing regressed.
  Measured on a copy of the store, since `search` writes access counters.

**Cost.** The pair index roughly doubles rebuild time on the LoCoMo fixture,
which is 272 documents of long conversation:

```
                    rebuild    query
phrase bonus off    267 ms     10.2 ms
phrase bonus on     520 ms     10.2 ms
```

Rebuild happens once per process or after a write, not per query, and the query
path is unchanged. For a 44-session Chinese corpus rebuild is 8.7 ms.

**Rejected.** Measured on the same fixture, discarded:

| change | hit@1 | verdict |
|---|---|---|
| BM25L length compensation (delta 0.5) | 0.6715 | +0.0013, noise |
| coverage re-rank (multiply by 1 + a(cov-1)) | 0.6688-0.6702 | flat or worse |
| distinct-term-count re-rank | 0.6728 | +0.0026, below the phrase bonus |

Coverage re-ranking failing is the third such result (D-020, D-024, D-039). It
says the same thing each time: BM25's order already contains the information a
post-hoc coverage term would add. The phrase bonus is different in kind -- it
recovers an ordering fact BM25 threw away, not a weighted copy of what it used.

**Caveats.**

- The stemmer is crude on purpose. `analysis -> analysi`, `boxes -> boxe`; both
  sides agree, so matching works and the token is not something a human reads.
- The stopword list is hand-written and English. A domain where `before` or
  `under` carries meaning would want a different list; none of the three
  benchmarks does, and LoCoMo's questions are ordinary conversation.
- The phrase bonus needs its pair index. It is off by default in `BM25` and on
  in `MemoryStore`, where the measured cost is paid once per rebuild.
- Every number above is retrieval, not answer quality. Nothing here changes the
  claim in D-011: the store reports evidence and the caller decides.

## D-042 Proximity: where the query words sit, not just whether they appear

**Date:** 2026-11-11
**Status:** Shipped. LoCoMo up, everything else measured unchanged.

**Context.** D-041 left LoCoMo at hit@1 0.6826 over 1531 answerable questions,
the weakest published number. A rank histogram of the misses (`bench/locomo/diagnose.py`)
narrowed it: 1045 questions already put the gold session first, **188 put it
second**, 75 third, and only 69 fell outside the top ten. On those second places
the gold and the winner had nearly the same coverage -- median 0.508 against
0.533 -- and scores within a few percent:

```
When did Caroline go to the LGBTQ conference?   gold rank 2
  session_5  18.65  coverage 0.96   <- returned
  session_7  18.15  coverage 0.96   <- gold
```

That is not a missing-word problem. Both sessions contain the question's words.
It is a *placement* problem: one conversation is about the conference, the other
mentions the same words in passing, and a bag of words cannot tell them apart.

**What changed.** One signal, `window_proximity` in `tokenize.py`: the fraction
of distinct query terms that share a window of 40 index tokens. Applied as
`score * (1 + alpha * proximity)`, so alpha = 0 is exactly the previous score.

The distinction from D-041's rejected coverage re-rank is the whole point. That
one asked *whether* the words are in the session and multiplied by a function of
the same BM25 already knows. This one asks *where they are* -- a fact the index
throws away -- and it is the third time in this project that recovering a
thrown-away ordering fact worked where reweighting known facts did not (the
phrase bonus in D-041 was the second, the read/write tokenizer split in D-019
the first).

**Measured.** `bench/locomo/proximity_sweep.py`, 5x6 grid over window and alpha.
Each cell re-ranks the store's own top-10 for that query, so the fold and the tag
filter are in the loop, but the store itself re-ranks all 272 candidates. That
difference is worth 0.0020, and it matters for how the grid is read -- see the
attribution note below the table:

| window | a=0.25 | a=0.5 | a=1 | a=1.5 | a=2 | a=3 |
|---|---|---|---|---|---|---|
| 20 | 0.6995 | 0.7002 | 0.7041 | 0.7002 | 0.7002 | 0.7022 |
| 30 | 0.6963 | 0.6995 | 0.7054 | 0.7061 | 0.7061 | 0.7080 |
| 40 | 0.6950 | 0.6989 | 0.7061 | **0.7080** | 0.7074 | 0.7067 |
| 60 | 0.6917 | 0.6976 | 0.7022 | 0.7061 | 0.7067 | 0.7061 |
| 80 | 0.6891 | 0.6969 | 0.6995 | 0.7015 | 0.7008 | 0.7008 |

Baseline 0.6826. **Every cell is above it**, and the weakest by a clear margin.

The block window 30-60 x alpha 1-3 is 12 cells spanning 0.7022 to 0.7080 -- a
0.0058 band whose floor is still 0.0196 above the baseline. `window=40,
alpha=1.5` is a point inside that band, tied for the top with `window=30,
alpha=3`, and the per-alpha spreads inside the block run 0.0013 to 0.0039. So
the exact value is a rounding decision rather than a fitted peak, which is the
rule D-037 applied to `SESSION_FOLD_BETA`. An earlier draft of this paragraph
said "30-60 all within 0.003", which the table does not support -- the alpha=1
column spans 0.0039.

**Three guards, each from a measurement that failed without it.** The full grid
above used a fixed window on ASCII words and would have shipped a regression on
the other two benchmarks if it had stopped there.

1. **Only ASCII words.** A Chinese query has no ASCII content words, so the
   signal cannot fire and Chinese is unchanged by construction -- the same scope
   rule, and the same structural reason, as the phrase index in D-041: Chinese
   indexes character bigrams, so adjacency is already in the index.
   Measured before the guard: Chinese hit@5 1.0000 -> 0.9750 and MRR
   0.9613 -> 0.9598. The losing question was `zh013` (`拒答难在哪里？`), where
   **every** candidate scored proximity 0.50 -- the query reduces to one content
   word plus a particle -- so the factor separated nothing while perturbing the
   turn-level fold. Chinese is now 0.9500 / 1.0000 / 1.0000 / 0.9613, unchanged.
2. **Documents under three windows are skipped.** A one-sentence belief has no
   passage, so proximity degenerates into document coverage while keeping a
   multiplier large enough to outvote BM25. Measured before the guard:
   PrecisionMemBench 74/77 -> 73/77, losing `negative-guidance-mongoose`, where
   a scope-bleed belief outranked the counter-signal one. With the guard every
   PMB belief is below the floor and PMB is 74/77, active 42/43, unchanged.
3. **Queries with fewer than five ASCII terms are skipped.** `bench/real/ab_probe.py`
   on a full snapshot of the real store (2,910 memories, 300 leave-one-out
   keyword queries): hit@1 **0.4867 -> 0.4067**, and every bucket fell -- 2-word
   0.230 -> 0.190, 3-word 0.580 -> 0.490, 4-word 0.650 -> 0.540. Two to four
   words is a lookup, not a question (D-039); proximity over two words has three
   possible values and is noise. `bench/term_count_probe.py` shows the boundary
   is clean: the real store's queries are 0% at five terms, LoCoMo's median is
   five (64.7% at five or more), PrecisionMemBench's is three.

   The stronger statement is the one that matters: **with the guard the store's
   retrieval is bit-identical to having the signal off entirely** --

   ```
   configuration      hit@1    hit@5    MRR      2-word  3-word  4-word
   proximity off      0.4867   0.6500   0.5584   0.230   0.580   0.650
   shipped (floor 5)  0.4867   0.6500   0.5584   0.230   0.580   0.650
   floor off          0.4067   0.6400   0.5035   0.190   0.490   0.540
   ```

   Every column of the shipped row equals the off row. On a corpus of keyword
   queries the feature costs nothing, which is what a guard is for.

   **Two of the three guards are now re-measurable, not just described.**
   `bench.guard_attribution_probe` switches the two constant-backed guards off
   and reports the benchmark each protects:

   ```
   guard             benchmark          shipped   guard off
   length floor      PMB pass             74/77       73/77
   term floor        LoCoMo hit@1        0.7054      0.7100
   term floor        real store hit@1    0.4867      0.4067
   ```

   The third guard is the ASCII filter on the query, which is a code path
   rather than a constant and so has no switch. Its cost is the measurement
   in item 1 above; reproducing it means deleting the filter.

   The real-store row has moved twice, both times for reasons worth recording.
   It first read 0.4433, measured before the ASCII filter existed; then 0.4267,
   after that filter but on a snapshot missing 13 memories (see the cost section);
   now 0.4067 on a complete snapshot. Each number was right for the code and data
   it was taken on, and none of them was right for the code and data that ship.
   A guard whose cost cannot be re-run is a story, which is why the switch
   exists. The ASCII filter
   is a code path rather than a constant and still has no switch; its
   measurement above is the record.

**Shipped numbers.**

| benchmark | metric | before | after | |
|---|---|---|---|---|
| LoCoMo | hit@1 | 0.6826 | **0.7054** | +0.0228 |
| LoCoMo | hit@5 | 0.9020 | **0.9086** | +0.0066 |
| LoCoMo | hit@10 | 0.9549 | 0.9549 | flat |
| LoCoMo | MRR | 0.7784 | **0.7921** | +0.0137 |
| Chinese | all four | 0.9500/1.0000/1.0000/0.9613 | identical | unchanged |
| PrecisionMemBench | pass / active | 74/77, 42/43 | identical | unchanged |
| LongMemEval-s | all four | 0.8660/0.9511/0.9660/0.8990 | identical | unchanged |
| real store | hit@1 | 0.4867 | identical | unchanged |

The shipped number is 0.7054, and neither the grid nor the first version of this
entry had it right. The grid re-ranks a top-10 window per query -- enough to
compare signals, not enough to price the configuration -- and had no term floor.
`bench/locomo/floor_attribution_probe.py` runs both through the store, which
re-ranks all 272 candidates:

```
                                             hit@1    hit@5   hit@10
no proximity (D-041 baseline)               0.6826   0.9020   0.9549
proximity, no term floor                    0.7100   0.9079   0.9556
proximity, term floor 5 (shipped)           0.7054   0.9086   0.9549
```

So the grid *understated* the signal by 0.0020 (top-10 window versus the whole
corpus) and the term floor costs **0.0046**, not the 0.0026 an earlier version
of this entry claimed from subtracting 0.7054 from the grid's 0.7080. That
subtraction was a guess between two differently-measured numbers, which is
exactly the error D-015 exists to prevent. Paying 0.0046 to leave the real
store's 0.4867 intact is still the right trade, and it is now a measured one.

By category, proximity helps where a question names an event and hurts where it
names a fact: open-domain 0.7586 -> 0.7919, temporal 0.6656 -> 0.6906,
multi-hop 0.4270 -> 0.4494, **single-hop 0.5552 -> 0.5445**. Single-hop is a
short factual lookup inside one session; the same boundary the term floor
encodes. The category table is published as measured, net positive.

**Cost.** `bench/locomo/cost_probe.py`, `bench/real/ab_probe.py` and
`bench/real/memory_probe.py`, three repeats each on an otherwise idle machine:

```
                              rebuild      query
LoCoMo (272 long sessions)    486-543 ms   12.2-13.2 ms   without proximity
                              474-631 ms   20.6-21.1 ms   with proximity  (~1.7x)
real store (2,910 short turns)   -           4.8-5.0 ms    either way (noise)
```

The rebuild column does not move because the sequence cache is a list append
alongside the `Counter` that was already being built. The query column nearly
doubles on LoCoMo and does not move on the real store, which is the same
boundary the guards draw: every LoCoMo session is 500-1100 index tokens and
clears the three-window floor, and only 9.8% of real memories do.

An earlier version of this table said 14.8 -> 46.9 ms. That was measured while a
reviewer was running benchmarks on the same box, and a 3.5x claim would have
been wrong by a factor of two. Repeats are cheap; the number is not.

Memory for the sequence cache on the real store: **+2.1 MB** (36.04 -> 38.15 MB
of index, 233,241 tokens over 2,910 documents). The tokens are references to the
strings the term counters already hold, not copies, so the delta is the list
slots and their overhead.

An earlier version of this paragraph said 2,897 documents for a stored 2,910,
and the discrepancy was a real bug rather than rounding: the probes copied the
database with `shutil.copy2`, which takes the main file and leaves the
write-ahead log behind. Thirteen committed memories lived only in the `-wal`.
`bench.real.probe.snapshot()` now copies through SQLite's backup API, which reads
the log, and every probe uses it. The retrieval numbers moved with the fix
(0.4700 -> 0.4867 on the same seed) not because those 13 memories were special
but because `build_queries` samples its queries from the store, so a different
snapshot is a different query set. Treat the real-store baseline as a property of
a snapshot and re-measure it, rather than as a constant.

The LoCoMo fixture is 272 entire conversations at 500-1100 index tokens each,
so every session clears the three-window floor and every question clears the
term floor. The real store is the other shape: median 63 index tokens, **9.8%
of memories above the floor**, and no query long enough to fire the signal. The
cost lands where the benefit is and nowhere else.

**Pruning: written, measured, removed.** The first version carried two bounds --
one from the terms a document contains at all, one from the maximum possible
boost -- and both were wrong in ways that returned fewer results than asked for:

- `>` where `>=` was needed meant `pool` was only truncated once it held
  `top_k + 1` entries, so the frontier was never assigned. It stayed `inf`, every
  later document passed the per-document test and was skipped, and `top_k=1`
  returned one document whatever the corpus held.
- `<=` where `<` was needed dropped documents that tie the k-th place. The final
  order breaks ties by insertion order, which is uncorrelated with the score, so
  a document whose best possible score equals the current k-th score can still
  belong ahead of it.

Both were caught in review, after a first set of tests passed them. That is the
part worth recording: the tests asserted "small `top_k` matches a full walk" over
documents that were 35-69 tokens, below the three-window floor, so proximity
never ran and all three alphas produced one ranking. A test that cannot reach the
code it names is worse than no test, because it reports success.

Fixing the comparisons was not the end. `bench/locomo.pruning_effect_probe`
instrumented `window_proximity` and counted calls: **271.6 per query out of 272
candidates, in both call shapes**. Neither bound fires at the shipped alpha. The
ceiling is 2.5x, so no realistic gap between neighbouring scores clears it, and
LoCoMo's sessions carry most of a question's terms, so the per-document bound is
near 1 as well. Sixty lines of bound arithmetic that never fire, and that had
already produced two wrong-answer bugs, is a worse trade than 8 ms -- so the
bounds are gone and `_apply_proximity` is a scoring loop and a sort.

**The tag filter does the work twice, and that is a real cost not fixed here.**
`MemoryStore.search` ranks the whole corpus and filters afterwards, because the
scope filter has to see the full ranking before truncating (D-025). On LoCoMo
that means every query scores proximity on all 272 sessions when only ~27 belong
to the sample it asked about -- about 90% of the work is on documents the caller
asked to exclude. Pushing the filter into the ranker would fix it; that changes
the `top_k` contract and is a separate decision.

**Rejected.** `bench/locomo/rerank_probe.py`, same fixture, each on top of the
published configuration:

| signal | best hit@1 | verdict |
|---|---|---|
| min-span (shortest window holding every term) | 0.6963 | +0.014, below the 40-token window |
| early-position (first match near the top) | 0.6826 | no effect at any alpha |
| window 100 tokens | 0.6982 | worse than 40 |

All three rows come from `bench/locomo/rerank_probe.py`, which takes its
`window_proximity` from the shipping tokeniser rather than reimplementing it.

`early-position` is recorded because it was the most plausible of the three and
did nothing: a session's matching passage is as often in the middle as at the
start.

A fourth variant was tried and is **not** in the table. Scaling the window as a
fraction of document length instead of fixing it in tokens scored 0.6937 and was
rejected -- but the parameter was removed with the rest of the pruning work, so
that number can no longer be reproduced. It is a note, not a result; anyone
reviving the idea should re-measure rather than cite 0.6937.

**Caveats.**

- The signal assumes a question names more than one thing. It is turned off
  below five ASCII terms, which means a long English question with a small
  vocabulary gets no proximity at all -- correct by the measurement, invisible
  to a benchmark that never asks one.
- The three guards are thresholds, and thresholds are where a future corpus will
  disagree. All three are now constants with the measurement attached
  (`PROXIMITY_WINDOW`, `PROXIMITY_BONUS`, `PROXIMITY_MIN_TERMS`,
  `PROXIMITY_MIN_DOC_TOKENS`, where 0 means three windows) rather than derived,
  so changing one is a decision with a number behind it -- and
  `bench.guard_attribution_probe` re-measures two of them on demand. The ASCII
  filter is a code path, not a constant, and has no switch.
- **A test that cannot reach the code it names reports success.** This file's
  first pruning tests asserted "small `top_k` matches a full walk" over 35-69
  token documents, below the 120-token floor, so proximity never ran and three
  alphas produced one identical ranking. The guard tests for the term floor and
  the ASCII filter had the same shape: deleting the guard they were named after
  left them green. Every guard test is now arranged so removing the guard flips
  its result, and that was checked by removing each one.
- Windows are counted in index tokens. Chinese indexes roughly two tokens per
  character, so a window that means "one passage" in English would mean "two
  sentences" there. The ASCII guard makes that moot rather than solving it: a
  Chinese proximity signal would need its own window, measured separately.
- **`Evidence.score` is no longer a BM25 score.** It is BM25 scaled by up to
  `(1 + PROXIMITY_BONUS)`, and whether that factor applies depends on the query's
  length, so the same session can carry a different score for two differently
  shaped questions about it. Ordering and within-result ratios are still valid;
  absolute thresholds and cross-query comparisons were already invalid (D-008)
  and are now more so. The field says this where it is declared.
  **`b4a_recall` returns it to clients** (`mcp_server.py`), rounded to three
  decimals and with no indication of scale, so an agent comparing a score from
  before this change with one from after is comparing two different units. The
  same warning already applied to the phrase bonus in D-041; this change widens
  it by a factor of up to 2.5 and deserves saying plainly rather than being left
  to be discovered.
- **A probe must isolate a bonus the store already ships.** `proximity_sweep`,
  `rerank_probe` and `diagnose` all read `store.search()` scores and apply a
  signal of their own. Once `PROXIMITY_BONUS` went live, the alpha=0 row stopped
  reproducing 0.6826 and started reporting the shipped result -- the probes were
  measuring their own output twice. `bench.retrieval.isolated_bonus` exists for
  this and all three use it. This is the D-015 failure in a new shape: the probe
  has to measure the shipping code, and it also has to *control* it.

## D-043 SQLite is a consequence of two constraints, not a comparison

**Date:** 2026-11-13
**Status:** In force. Revisit the index layer, not the database, when a local
write costs more than a second before the next query is answerable.

**Context.** After 42 entries, none records why the store is SQLite. It arrived
as the intersection of two earlier decisions -- D-004 (no dependency before a
measured win) and D-013 (position at "Chinese + no model + single file") -- and
was never compared against an alternative. The fair question is whether that was
reasoning or inertia from `neural-memory`. This entry answers with measurements
and states where the choice stops holding.

**The fact that decides most of it.** SQLite is not the retrieval engine. Rows
are read into an in-memory BM25 index, every search ranks that index, and the
only write a search makes is one transaction crediting the turns that matched
(`store.py`, `_ensure_fresh` and the `executemany` at the end of `search`). An
engine swap would therefore leave recall and ranking untouched. It would change
write cost, portability and the process model -- which is what is measured here.

**Measured.** `bench/storage/probe.py` against a 2,925-row snapshot of a real
store, repeated runs on an idle machine:

| | 2,925 rows |
|---|---|
| db file | 3.35 MB |
| index tokens (the `tokens` column) | 242,398 (83 per memory) |
| resident (whole store object graph) | 35.12 MB |
| resident per token | 145 bytes |
| resident per memory | 11.7 KB |
| full scan, 16 columns | 25-27 ms |
| open and build the index | 353-403 ms |
| **first search after a local write** | **402 ms** |
| query, 2-3 keywords | 3.8-4.6 ms |
| query, 40-character sentence | 20.7-25.8 ms |
| write per search (1 commit, 5 rows) | 0.12-0.17 ms |

**The row that matters is the one marked in bold** -- and D-049 has since made it
cheap. That 402 ms was `add()` setting `_dirty` so the next `search()` rebuilt the
whole index. `add()` now extends the index in place (D-049), so the same column
re-measures at 3.1 ms on the current snapshot. The text below is kept because it
records why this path is easy to miss, not because the cost still stands: a
read-only benchmark never touches it, so the first version of this probe reported
the open cost and left writes looking free. The remaining per-write cost is the
deferred `BM25._touch_stats` pass, ~11 ms, and it lands in that column.

For the same reason `PRAGMA data_version` is not the 55us win an older docstring
in `store.py` implies. The pragma costs 6.4 us (measured, 200 samples), and when
it reports a sibling's commit it still triggers a full rebuild of that process --
now 499 ms on 3k rows rather than the 402 ms wall-clock the write cycle used to
pay at every search. A long-lived MCP server and a CLI on one file therefore pay
that once, when one of them writes and the other then queries.

`resident` is the whole object graph, not an isolated index: `Memory` instances,
`_by_session`, `_by_id`, the per-session lowercase text, the term counters and
the sequence cache. That is the number competing for RAM, so it is the number a
budget should use; `tracemalloc` sees Python objects and not allocator overhead,
so treat it as a lower bound. The corpus is a live store: a re-run one memory
later reports 2,926 rows and 35.23 MB. These are properties of a snapshot (D-042
made the same point about the real-store baseline), not constants.

**Not attributable to proximity.** Keyword queries are ~5x faster than
40-character ones, and it is tempting to call that the proximity pass. It is not:
`PROXIMITY_MIN_TERMS` is 5, it counts only ASCII alphabetic terms
(`tokenize._phrasable`), and only 3 of 48 sampled queries clear that bar. The
difference is query length. The probe now prints the fired count so the two do
not get conflated again.

Linearity was checked on synthetic stores at 34 tokens per memory, shorter than
the real corpus. **These are pre-D-049 numbers: read the `first search after write`
column as history, not as current cost.**

| rows | resident | per token | open | first search after write (then) |
|---|---|---|---|---|
| 3,000 | 17.5 MB | 169 B | 169 ms | 182 ms |
| 20,000 | 111.9 MB | 162 B | 1,289 ms | 1,424 ms |

Per-token cost moves 4% across a 6.7x range, and the rebuild scaled with it. The
synthetic corpus is template-generated and far more repetitive than real
memories, so its query latency is pessimistic; its size and open-time numbers are
the usable part.

**Re-measured after D-049 (2026-12).** `add()` now extends the index instead of
setting `_dirty`, so the write-adjacent column collapsed: 18.5 / 15.1 / 14.7 ms
across three runs on the same 20,000-row shape, and 3.1 ms on a 2,999-row snapshot.
`open` did not move with it -- 1,463 / 1,523 / 1,548 ms at 20,000 rows, 499 ms at
3k -- and that is now the only one-time cost left to watch. Archived as
`bench/results/storage-probe.json`; re-run with
`python -m bench.storage.probe --synth 20000`. The resident figures below still
hold because they measure the object graph, which D-049 did not change.

**Projected.** At 83 tokens per memory and 145 bytes per token:

| memories | resident |
|---|---|
| 10,000 | 120 MB |
| 100,000 | 1.2 GB |
| 1,000,000 | 12 GB |

Read that against the open-time rebuild, not the file size. The number this
paragraph originally cited -- first query after a write costing 1.4 s at 20k rows,
so the design stops being usable long before RAM runs out -- was measured before
D-049 made `add()` extend the index instead of dirtying it. Re-run on the same
synthetic shape it is now 15.1 / 14.7 ms (three runs, `bench/results/
storage-probe.json`), and 3.1 ms on the 2,999-row snapshot. The warning survives
only for the **open** path: 1.5 s at 20k rows, 499 ms at 3k, paid once per
process. An agent that writes and then reads no longer meets the rebuild.

The two corpora still do not convert cleanly -- the real store packs 102 index
tokens per memory against the synthetic 34 -- so a resident extrapolation should
be re-measured rather than scaled. **Reproduce:**
`python -m bench.storage.probe --synth 20000 --json bench/results/storage-probe.json`
(`--db <copy>` for the real store; never the live file).

**An accounting gap, stated rather than smoothed.** D-042 reports 38.15 MB of
index over 233,241 tokens (163.6 bytes per token) for the same store. This entry
reports 35.12 MB over 242,398 tokens (145 bytes per token) on a later snapshot.
The two differ by 12% and the earlier measurement does not record its method, so
this entry does not claim D-042 was wrong; the extrapolation uses the numbers
from one run of one probe, and anyone comparing the two should re-measure rather
than subtract.

A second stale number turned up the same way. The README's rebuild column says
3.9 ms for 127 turns and 29 ms for 1,016; re-measured against one real store the
figures are **18.0, 101 and 393 ms** for 127, 1,016 and 2,925 turns. The table
predates the phrase pair index (D-041) and the sequence cache (D-042), both of
which live in the rebuild. The README now says so next to the table instead of
quietly carrying a number that contradicts the 402 ms above.

**Alternatives, each losing on a constraint rather than on taste.**

- **JSONL, or one file per session.** Loses transactions, the per-search commit
  that credits access counts, and cheap concurrent reads. Crash recovery becomes
  hand-rolled.
- **DuckDB.** An analysis engine with one writer, and not in the standard
  library. This workload is writes and point reads, not column scans.
- **LMDB / RocksDB.** No SQL, compiled dependency. Breaks the zero-dependency
  install that D-004 and `pyproject.toml` still hold to.
- **PostgreSQL / MySQL.** A service to install, a port and credentials to own.
  Breaks "single file" from D-013 and the `pip install` story in the README.
- **A vector store.** Breaks the zero-model core (D-004, `landscape.md`). At most
  an optional second retriever, never the store of record.

**Where SQLite earns its place, in shipping code rather than in principle.**

- `journal_mode=WAL` + `synchronous=NORMAL`: every search commits a write, and
  the default rollback journal would fsync per commit. Both are per connection;
  a bare `sqlite3.connect` defaults to `FULL`, which is why this probe sets it
  explicitly.
- `PRAGMA data_version`: two processes can hold the file, and a stale index is
  worse than a slow one. Cost 6.4 us, consequence 400 ms -- see above.
- `ORDER BY rowid`: write order, because `created_at` has second precision and
  ties are otherwise resolved arbitrarily.
- `backup()`: not on the hot path, but it is the only correct snapshot. A file
  copy drops the `-wal` and lost 13 committed memories (D-042);
  `bench.real.probe.snapshot` is where that lives.

**What the `neural-memory` lineage actually is.** The shape is shared; the
architecture is not. neural-memory's own brain file -- at the default location
`bench/nmem/import_to_b4a.py` already documents -- is also SQLite, with **37
application tables** next to the FTS5 shadow tables and **6 FTS5 triggers**
(`fibers_ai/ad/au`, `neurons_ai/ad/au`) whose bodies all call `cjk_spaced()`:
a user function that inserts spaces between Han characters at write time so
`unicode61` can index them. Counted from `sqlite_master` over a read-only URI;
the query is in the reproduce block below, because a number here is otherwise
unreproducible. The path is deliberately not repeated here -- the checker in
`tools/` refuses machine-local paths in published files, and it caught the
first draft of this entry.

`store.py` opens by rejecting that exact approach: FTS5's tokeniser cannot be
replaced from Python, `unicode61` treats a Han run as one token, and pre-spaced
text has to be kept in step with triggers. `bench/nmem/` exists because that
database is a real corpus with real recall history, not because it is a template.

**The gap this entry does not close.** "Single file" in D-013 was chosen because
it was the unoccupied position in `landscape.md`, not because it was measured as
the best option. No user has run this at 100k memories. The projection is
arithmetic on one 2,925-row corpus.

**Exit condition.** Revisit the index layer, not the database, when a local write
costs more than about a second before the next query can be answered. On this
machine and this corpus that lands near 7k memories: 402 ms at 2,925, scaled
proportionally. It is an extrapolation from one point, not a measurement, so
treat the crossover as approximate. It arrives well before the resident index
becomes a memory problem. The second trigger is non-technical: a requirement for
more than one writer process, which no measurement here addresses.

At that point the order is an on-disk inverted index or FTS5 with a compiled
tokeniser, with SQLite still holding text and metadata. Only a remote or
multi-writer deployment argues for a server database, and that is a different
product. This entry deliberately does not patch the rebuild: incremental index
maintenance is a design change with its own measurements, and it should not
arrive as a footnote to a storage choice.

**Reproduce.**

```bash
python -m bench.storage.probe --db <copy-of-store>
python -m bench.storage.probe --synth 20000
```

The `neural-memory` counts, read-only, without touching memory text. Point it
at that project's brain file, which is where `bench/nmem/` reads from:

```python
import sqlite3, sys

c = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
for typ in ("table", "trigger"):
    names = [n for (n,) in c.execute(
        "select name from sqlite_master where type=?", (typ,))]
    print(typ, len(names))
print([n for (n,) in c.execute(
    "select name from sqlite_master where type='trigger' and sql like '%cjk_spaced%'")])
```

Run it on an idle machine: an earlier draft of a D-042 latency number was
measured while benchmarks ran in parallel and was wrong by 2x.

---

## D-044 Explicit corrections are reachable through MCP

**Context.** Recording an initial test count and its later correction through
MCP left recall returning the old count. The store already supported
`supersede(old, new)`, but MCP exposed neither that operation nor memory IDs.
An agent could append the correction but could not identify it as a replacement.

**Decision.** Add `b4a_supersede(old_id, new_id)` over the existing store method.
Remember, recall and session expose memory IDs; session turns also show the
replacement link. The caller chooses which fact is replaced, and both turns
remain stored. Cycles are refused before changing the store.

**Measured.** Run as `tests/test_mcp_server.py::test_correct_memory_through_mcp`
and reproduced by hand against this store. A query for "filesystem"
initially matches the note recorded first; after `b4a_supersede`, the same
query returns the replacement session and names its `memory_id`, while
`b4a_session` on the original still returns its own text with
`superseded_by` pointing at the replacement. Three properties were checked
separately because each is a silent-wrong-answer bug if it breaks:

- Cycles. `_current(new_id, stop_at=old_id)` walks the target chain before
  any write, so a link that would close a loop is refused with the store
  unchanged. Verified at length: an A->B->C chain refuses C->A and B->A,
  a self-link is refused, and a 100-node chain refuses its closing link.
  The same walker already returned None on a corrupt chain, so a hand-edited
  cycle makes search return fewer rows rather than hang.
- Idempotence. Replaying the same `(old, new)` pair five times leaves the
  replacement's token column at 17 terms, unchanged: `dict.fromkeys` in
  `supersede()` deduplicates the inherited vocabulary.
- Term inheritance (D-027) still applies. "main store is MySQL" superseded by
  "migrated to PostgreSQL" is matched by the query "main store", which the
  new text does not contain.

Only the MCP surface changed; the retrieval algorithm is untouched, which the
unchanged Chinese benchmark confirms (hit@1 0.9500, hit@5 1.0000, MRR 0.9613).

The cost is linear in chain length, not constant: every new link walks the
target chain once. 100 nodes measure as instant, and the store's 2,910 rows
are single-turn sessions, so this does not bite today. It is written down
here so nobody assumes the check is O(1) when a future caller builds long
chains.

---

## D-045 A correction keeps the scope it was filed under

**Context.** D-027 fixed the word-shaped version of this problem: a hit on a
superseded memory resolves to its replacement instead of disappearing, because
the replacement genuinely lacks the old wording. Tag filtering is the same
failure one layer over. A memory filed under `scope:infra` and corrected into a
memory filed under `scope:frontend` became invisible from `scope:infra`, and
that is the scope the caller who filed it is still querying:

```
old: deploy target is 192.0.2.10   tags: scope:infra
new: deploy moved to 198.51.100.7  tags: scope:frontend

search("deploy", tags=["scope:infra"])  before -> [new]   after the link -> []
```

The row carrying the scope label is not the row the result resolves to, and
`_visible()` judges the resolved row. Nothing raised; the answer was just gone.

It also left the caller unable to read their own result. `Evidence` said which
memory the retrieval was credited to, but not which memory the *score* came
from, so a row showing `score 7.49` beside `coverage 0.00` had no explanation
anywhere in the payload.

**Decision.** `supersede()` now copies the old memory's tags into the
replacement, exactly as it already copies its index terms, deduplicated the same
way (`dict.fromkeys`). A chain therefore carries every scope that any link in it
was filed under, which is what "the correction still answers where the original
did" means in practice.

`Evidence.score_source` names the memory whose text produced the score, and is
empty when nothing was redirected -- an ordinary hit needs no second pointer to
itself. `_evidence_row` forwards it, so MCP clients see it.

`unsupersede(old_id)` clears the link and makes the old memory current again.
It restores retrieval, not the inherited vocabulary: the merge is one-way
because the pre-link values of the replacement's `tokens` and `tags` were never
recorded, and subtracting them would be guessing at which of them the
replacement owned beforehand. That limit is written down rather than hidden,
and a test pins it.

**Rejected.** Inheriting tags was the alternative, not the obvious move.

- *Add the old tags to *every* search's filter instead.* Would have made a
  scope-filtered query match memories that were never filed under it, which is
  the opposite error and worse: a scope exists to exclude. The tag-inheritance
  version leaves `scope:billing` returning nothing, verified.
- *Make `_visible` check the union of old and new tags without writing them.*
  Same result for this query, but the resolved `Memory` still reports only its
  own tags, so a caller who then filters locally on the returned row's tags
  excludes the result they just retrieved. Writing them into the row keeps
  `search()` and the row it hands back agreeing.
- *Undo by subtracting the inherited tags on `unsupersede`.* The old values were
  never stored, so this cannot be done correctly. Rejected as unsound rather
  than unimplemented.

**Measured.** 439 tests pass; ruff check and format clean. Chinese benchmark
unchanged: hit@1 0.9500, hit@5 1.0000, hit@10 1.0000, MRR 0.9613, abstention
12/19 -- tag inheritance is a write-time column merge, so no retrieval number
may move, and none did.

Every number below is reproduced by `tests/test_supersede_scope.py` and
`tests/test_unsupersede.py`, each written and observed failing before the fix:

- Cross scope: `scope:infra` query after the link returns the correction
  (before: empty). A `scope:billing` query still returns nothing, so the filter
  did not widen.
- Idempotence of the tag merge: linking the same pair four times leaves the
  replacement at `('scope:c', 'scope:a', 'scope:b')`, unchanged.
- Chain convergence: A->B->C leaves C holding all three scopes, and a query
  under A's scope still reaches C.
- `score_source` names the old row while `memory_id` names the new one on a
  redirected hit, and is `""` otherwise.
- `unsupersede` restores the old memory as current, returns False on a second
  call rather than raising, and leaves the rest of a chain intact.

## D-046 Linking a correction costs one row, not one rebuild

**Context.** `supersede()` opened with `self._ensure_fresh()` and closed with
`self._dirty = True`. In a loop that means every link rebuilt the whole index on
entry: 50 links, 49 rebuilds, counted. `add()` has never done this -- it appends
the new row to the in-memory index directly and defers the rebuild -- so a bulk
import was linear while a bulk correction was quadratic in the corpus size.

Measured on an idle machine, median of 5 runs, 200 / 1000 / 3000 memories:

```
            n=200     n=1000    n=3000
add         0.43ms     0.38ms    0.42ms     (constant)
supersede   5.81ms    28.49ms   91.22ms     (linear in corpus)

99 links on a 2000-row store, before: 8.90s   (0.15s after)
```

`unsupersede()` had the identical opening line and the identical cost.

This was not introduced by the MCP correction tool; it predates it, in
`d212ff4`. What it means is that the feature D-044 added -- an agent recording a
correction -- got slower the more the agent had remembered, which is exactly
backwards. An agent with a small corpus notices nothing; an agent worth using
this feature on pays the most.

**Decision.** The two link methods no longer rebuild the search index. They
read what they need from SQLite (`tokens`, `tags`) and walk the chain through
`_by_id`, and neither of those needs BM25. A new `_ensure_chain_fresh()` keeps
the one check that is genuinely required -- `PRAGMA data_version`, which moves
when *another* connection commits -- and skips the rebuild that a local write
never justifies.

Because the index update is now deferred rather than performed, the in-memory
rows must carry what the write just committed: `supersede` patches
`_by_id[old_id].superseded_by` and refreshes `_by_id[new_id].tags` (the
replacement's tags changed when it inherited the old row's), and
`unsupersede` clears `_by_id[old_id].superseded_by`. Without those patches the
*next* call runs before any search has rebuilt the index, and the cycle guard
walks a chain the database already advanced or already undid.

`_dirty = True` stays. The next read still rebuilds -- the inherited terms D-027
and D-045 merge into the replacement's `tokens` column have to reach BM25
eventually. What changed is that the rebuild happens once, on the next search,
instead of once per link.

**Rejected.** A full-rebuild-per-link was the status quo, not an alternative to
beat.

- *Add an incremental `index_tokens` to BM25.* The obvious "proper" fix, and the
  larger one. It is not needed to remove the quadratic term: the link methods
  never query the index, so skipping the rebuild entirely is enough. Building an
  incremental index would add a second code path that has to agree with
  `index_tokens` on duplicates, deletion and fold rules, for no measured gain
  on this path.
- *Rebuild lazily inside `_ensure_chain_fresh` when the chain looks stale.*
  Cannot distinguish "stale because this process wrote" from "stale because
  another process wrote"; the `data_version` check already makes that
  distinction exactly.
- *Drop `_dirty` and never rebuild after a link.* Would strand the inherited
  vocabulary outside the index: the correction would resolve correctly inside
  this process (the row is patched) and not be found by a fresh process reading
  the database, until some unrelated write triggered a rebuild. The tokens are
  in the column precisely so any reader sees them; deferring is safe, dropping
  is not.
- *Keep `_ensure_fresh` and make the rebuild cheap.* The rebuild is linear in
  the corpus by design (it re-segments the corpus for the score). Making it
  cheap for a corpus that is not changing is a different problem, and copying it
  into the link path would still pay O(n) per link.

**Measured.** After the fix, same machine, median of 5:

```
            n=200     n=1000    n=3000
supersede   0.20ms     0.23ms    0.25ms
unsupersede 0.11ms     0.12ms    0.16ms

99 links on a 2000-row store: 0.015s   (was 8.90s, 593x)
```

Retrieval is unchanged, verified: 448 tests pass, ruff check and format clean,
Chinese benchmark identical to the digit (hit@1 0.9500, hit@5 1.0000,
hit@10 1.0000, MRR 0.9613, abstention 12/19). This is a write-path change; no
read-path number may move, and none did.

`tests/test_supersede_cost.py` pins both properties, and each test was observed
failing before the fix. Two of them exist because a mutation test showed the
first draft was green against a broken implementation:

- *The charge itself.* 50 links must cause at most one rebuild. Counted through
  a patch on `_reload`, not asserted as a wall-clock bound: a millisecond
  threshold passes on a fast machine while O(n^2) remains, and fails on a slow
  one while the code is right. Bound is 1, not 0 -- a store that has never been
  read is legitimately dirty.
- *The unlink reaches the very next link.* `unsupersede(A)` then
  `supersede(B, A)` must be accepted: legal in the database, refused if the
  in-memory row still points A at B. This test was added after mutation testing
  showed that dropping the `_by_id` patch in `unsupersede` left the suite
  green -- the deferred rebuild covered for it everywhere except here.
- *Another connection's commit is still noticed.* A second `MemoryStore` on the
  same file links two rows; this process must refuse the cycle when asked to
  close it. Guards the one thing the deferral could have broken.
- *A search after a link still sees the inherited terms.* The rebuild is
  deferred, not dropped; D-045's tag merge must still be visible.

Mutation-checked: restoring `_ensure_fresh()` in `supersede`, dropping either
in-memory patch, and removing the `data_version` check each turn at least one
test red. Recorded because a test that cannot fail is not evidence.

**The entry-point half was unobservable until a dirty store existed.** The
guards here come in two halves -- the entry paying a rebuild, and the exit
marking the index dirty -- and because `add()` extends the index in place, a
loop seeded by `add()` leaves `_dirty` False, where the two entry points behave
identically. Probing them directly on the shipped code, with `_dirty` set first:

```
                             reloads caused by supersede()
shipped (_ensure_chain_fresh)   0
mutated (_ensure_fresh)         1
```

So the difference was real and no test could see it. `_dirty = True` is
reachable in production -- `add_document` and `set_document` both return False
when the index cannot be patched -- which makes the state worth a test rather
than a contrivance.
`test_a_chain_call_does_not_pay_for_a_dirty_index` sets it and asserts both
halves in one read: the chain call causes 0 reloads, the next search causes
exactly 1. With that case in place the entry-point mutation goes red for
`supersede` and for `unsupersede`; without it, both stayed green while the
exit-point mutation went red on its own. A mutation matrix is the only thing
that separates "this test is weak" from "this site is equivalent" -- measured
site by site, not inferred from the suite's colour.

## D-047 A fact is true for a window, and `as_of` asks inside it

**Context.** The competitor framing, verbatim from Graphiti's README: "Facts
have validity windows. When information changes, old facts are invalidated --
not deleted." Supersession already delivered the second half. `supersede()`
keeps the replaced row and drops it from results, and D-027 makes a hit on it
resolve to its replacement. What it never did is answer a question asked in the
past tense:

```
2026-01-15  deploy target is 192.0.2.10
2026-06-01  deploy moved to 198.51.100.7
            supersede January -> June

search("deploy target", as_of="2026-03-01")   before -> 198.51.100.7
```

March's answer was in the database the whole time. Every read withheld it by
design, so this is not a ranking problem and no tuning touches it. The row was
there; the model of *when* was missing.

This is the gap that separates "we keep old rows" from "we know what was true
then", and the benchmark already had a question type that could not be scored
honestly without it: `temporal-reasoning` (hit@1 1.0000) was passing on questions
whose answers never changed, which measures date parsing rather than history.

**Decision.** Two columns and one argument.

- `memories.valid_from TEXT NOT NULL DEFAULT ''` and `valid_to TEXT`. Backfilled
  from `created_at` on migration, so an old database gains windows at the
  instant it was written rather than failing to open. `data_version`-based
  freshness means the migration runs once, on first open.
- `add(..., valid_from=None)`. Learning a fact now and recording that it was
  true last quarter are different events; `created_at` answers the first,
  `valid_from` the second. `remember()` passes it through all three of its
  branches.
- `search(..., as_of=None)`. When a date is given, visibility is decided by the
  window alone and `include_superseded` loses its vote -- letting "show me
  everything" widen a dated read to every era at once would answer a March
  question with June's memory, which is the failure the feature exists to stop.
- `supersede(old, new, *, valid_to=None)` closes the old window at
  `new_mem.valid_from`, not at `now()`. When a change took effect and when it
  was announced are not the same instant; a backdated correction must not leave
  the old fact alive for months it was already wrong. An explicit `valid_to`
  wins, and a window that ends before it starts raises `ValueError` instead of
  being stored inverted.
- The window is half-open, `[valid_from, valid_to)`. At the instant of
  replacement exactly one memory answers, not two.
- An unparseable timestamp counts as *visible*. A row holding `yesterday-ish` is
  corrupt, and dropping it would convert a formatting mistake into data loss --
  the failure class D-018 is about. Windows compare as datetimes, not strings,
  so a hand-written offset still lands in the right place, and a bad value
  reaching `add()` raises `ValueError` rather than being silently rewritten.

`corpus_missing` keeps the whole corpus, while `term_frequencies` uses the era's
texts. These are two different questions and D-018 is why they must stay
separate: `corpus_missing` asks "has this word ever been written down",
`term_frequencies` asks "does anything in this era contain it". Feeding the era
corpus to `corpus_missing` would report a word as never recorded when the truth
is that it had not been recorded *yet*, which is the 27-false-refusals bug
wearing a date. MCP's empty-result `note` was split three ways for the same
reason, and a bad `as_of` is now a tool error instead of `-32603 internal error`.

**Rejected.**

- *A separate `memory_history` table with a row per version.* Doubles the write
  path and every reader, to answer a question the row itself can answer. The
  invalidated memory is still in `memories`; it only needed to say when.
- *Logical delete plus replay to reconstruct the past.* Replay means a search
  has to rebuild state up to a date, which puts a linear cost on the read path
  for every query -- the opposite of D-046's direction.
- *Derive `valid_to` from `superseded_by` instead of storing it.* It works until
  the replacement is itself replaced: the chain then holds the new fact's window
  but not the old one's end, and every reader has to walk the chain to recover
  a number that was known at write time.
- *A closed interval `[valid_from, valid_to]`.* A closed interval makes the
  switch instant belong to both facts, so a dated search returns the old answer
  and its correction together. Half-open costs a one-character change and
  removes the ambiguity at the boundary.
- *Let a model extract timestamps from prose.* The core is model-free by
  contract (rule 2 in AGENTS.md). A caller that knows the date passes it; one
  that does not gets `created_at`, which is honest about what is known.
- *Feed the era corpus to `corpus_missing`.* See above: it converts "not yet
  recorded" into "never recorded", and those are the two fields D-018 spent 27
  refusals separating.

**Measured.** `tests/test_bitemporal.py` (20 cases, written before the
implementation, each observed failing first) and
`tests/test_mcp_server.py::TestBitemporalThroughTools` (9 cases, through the
tools an agent actually calls). Full suite 477 passed, `ruff check` and
`ruff format --check` clean, and the Chinese benchmark is identical to the
digit: hit@1 0.9500, hit@5 1.0000, hit@10 1.0000, MRR 0.9613, abstention 12/19.
Retrieval was not supposed to move and did not.

Five mutations, each applied alone to the working tree and reverted:

- *Era corpus fed to `corpus_missing`* -> red (`test_an_empty_dated_result...`).
- *The `note` wording collapsed back to one sentence* -> red: a dated empty
  result said "did not contain, as of" about a word the corpus never held.
- *`ValueError` allowed to escape to the tool layer* -> red.
- *`build_evidence` drops the window from the rows it emits* -> red.
- *`_with_refs` expands refs ignoring `as_of`* -> **green, 476 passed**, and
  that is the entry worth keeping. The first draft of the guard had no test
  that could reach it: refs are expanded *after* ranking, so a case had to be
  built where the hub memory is the only hit and both refs arrive through it.
  Built that way it fails in two directions at once -- the ref that is inside
  the window disappears (superseded *now*, so the now-rule hides it) and the
  ref that is true only later leaks in (not superseded yet, so the now-rule
  admits it): `test_expand_refs_respects_the_window_it_is_asked_about` ->
  red. Recorded because a test that cannot fail is not evidence, and because
  the mutation was what found the blind spot, not review.

## D-048 A patch replaces the row in both views, not just one

**Context.** This is a bug that had been in the store since supersession
existed, found while building `as_of` (D-047) -- not a feature of that commit.
`_reload` and `add` assign the *same* `Memory` object to both `_by_id` and
`_by_session`, so at load time there is exactly one value per row. Every
in-place change then broke that: five `dc_replace` sites (`reinforce`,
`_refresh_weights`, both halves of `supersede`, `unsupersede`) wrote the new
object into `_by_id` only. `Memory` is frozen, so a corrected row is
*necessarily* a different object, and `_by_session` kept the old one forever.

Nothing repaired it, and the reason is structural rather than an oversight in
one call site: none of those paths set `_dirty`, because no row's tokens
changed -- `reinforce` and `decay` move `weight`, `supersede` moves
`superseded_by` and `valid_to`, and the search index does not model any of
them. `_ensure_fresh()` was therefore never asked to rebuild, and `session()`
read a map nothing had touched.

The symptom showed up in the CLI: `supersede` reported the window closed, and
the very next line printed "now ends at None". The database and the ranking
were both right; only the second map was stale.

```
                      _by_id           _by_session        database
after supersede       valid_to set     valid_to None      valid_to set
```

**Decision.** One helper, `_patch(mem)`, replaces the object in `_by_id` and
in the matching slot of `_by_session` in the same call, and every `dc_replace`
site goes through it. A linear scan inside the session's turn list is cheap
because the id is already in hand and no caller patches more than one row per
operation.

`_by_session_memory()` -- which backs the CLI's "now ends at" line and the id
echo after `add` -- now refreshes before reading, and reads `_by_id` instead of
walking `_by_session`. A long-lived MCP server holding a handle from startup
would otherwise print a window that closed hours ago.

**Why this could not wait for D-047's scope to be "done".** A stale `weight`
only misranks, which is survivable. A stale `valid_to` reports a window that
already closed, so `as_of` would answer a March question with a June fact --
the exact failure D-047 exists to prevent, reintroduced through the second
map. The feature could not ship honestly without the fix, which is why it
travelled in the same commit rather than a later one.

**Separate from D-027.** D-027 makes a *search hit* on a superseded row
resolve to its replacement. That is about ranking and visibility, and it was
always correct. D-048 is about the session view, which no search consults.

**Measured.** `tests/test_bitemporal.py::TestTheTwoViewsAgree` (6 cases) covers
`supersede`, `unsupersede`, `reinforce`, `decay` and two cross-handle reads of
the same file. Suite 492 passed at the time; retrieval unchanged at hit@1
0.9500 / hit@5 1.0000 / hit@10 1.0000 / MRR 0.9613, abstention 12/19.

**The mutation worth recording.** Dropping the `_ensure_fresh()` from
`_by_session_memory` left the suite **green**. Every other bitemporal test
reads through `session()`, which had its own refresh, and the CLI tests shared
one handle, so no test had a second handle reading a row the first had
patched. The cross-handle test added with this fix
(`test_a_by_id_read_sees_another_stores_write_when_it_is_not_the_owner`) fails
under that mutation and passes without it -- it was written after the mutation
escaped, to make the guard reachable. Third instance of the same lesson as
D-042 and D-050: a green test over an unexercised branch is not evidence.

**Rejected.**

- *Keep two maps but copy the object into both on every read.* Turns every
  read into a write and still leaves a window where they disagree.
- *Drop `_by_session` and build the session view from `_by_id` on demand.*
  `session()` is on the CLI and MCP read paths; a scan per call replaces a
  stale value with a cost, and the two maps exist precisely because the
  session order is rowid order that `_by_id` does not carry.
- *Make `reinforce` set `_dirty` so the next read rebuilds.* Rebuilding the
  whole index cannot repair `_by_session` at all -- `_reload` is what would
  fix it, so this would pay a rebuild to fix nothing, and the flag is for the
  search index, not the views.

## D-049 A write extends the index instead of dirtying it

**Context.** D-046 left one asymmetry standing and said so: linking a correction
no longer rebuilt the index, but `add()` still did not extend it. `add()` appended
the row to the in-memory row lists and set `_dirty = True` in the unbatched case,
so the *first* search after any write paid a full rebuild. D-046's "the rebuild
happens once, on the next search, instead of once per link" is the same cost
seen from the other side: once is still a whole corpus walk.

Measured on a 2,930-row copy as a HEAD-vs-working-tree A/B (`ab_incremental.py`,
median of 3, warm process, ms):

```
                              HEAD cf16ea7    working tree
add                                  2.22           3.43
search after one write             408.14         16.27
search, steady state                 4.58          4.42
batch of 50 writes                  37.65         38.88
search after a batch               393.05         16.67
```

The one number that moved is the one that was quadratic in use: an agent that
writes and then reads pays 408 ms per read cycle, which is the entire point of
a store that keeps working while the agent works.

**Decision.** `BM25.add_document(doc_id, tokens)` appends to the inverted index
in place: per-term postings, the length table, `_n`, the doc count. `_fuzzy_vocab`
is initialised in `__init__` so the append path never has to wonder whether it
exists. `store.add()` calls it instead of setting the dirty flag, and the
incremental path now runs inside `batch()` too -- there the rows are already in
memory, so rebuilding them at the end repeats work the writes had done.

Three parts of a rebuild cannot be extended in place, and pretending otherwise
would be the bug:

- **`_idf` is recomputed in full, not per changed term.** `_n` changes, and every
  idf is a function of `_n`; "recompute only the terms I touched" is arithmetic
  about *which* terms changed, not about *how many*. Measured at 9.9 ms for
  25,715 terms and 11.3 ms total for the stats pass -- cheap next to the 299.2 ms
  term walk it replaces.
- **`_avgdl` is recomputed by summing lengths, not by an incremental formula.**
  The incremental form (`avgdl*n/(n+1) + len/(n+1)`) drifts in floating point
  against the summation the next rebuild will do, and a drift of one ulp is
  enough to flip a tie. This store breaks ties by insertion order precisely so
  results do not depend on accidents; an accumulator that quietly disagrees with
  its own recomputation would put them back.
- **`_stats_stale` is a flag, not a computation.** The three derived tables are
  built lazily on the next `search()`, after the early return on an empty index.
  Inside a batch, 50 writes would otherwise do 495 ms of identical arithmetic
  before anyone asked a question.

**The 80/20 split, measured.** Rebuild decomposed on the same 2,930 rows in the
same configuration (`rebuild_split.py`, three rounds):

```
full rebuild            376.5  385.5  397.9 ms
SQL row fetch            27.4   27.6   31.3
prepared statements      21.6   22.7   27.7
index_tokens walk       299.2  324.1  330.7    (80% of the rebuild)
idf map                   8.7    9.0   10.6
one document insert       0.001 ms
```

So the append is not a compromise to avoid a redesign: the walk it skips *is*
the rebuild, and the tables it defers cost 11 ms in total.

**A measurement trap, recorded so it is not repeated.** A first probe run
reported a vocabulary of 25,888 terms against the store's 25,715, and 272.2 ms
for a walk the store does in 299.2 ms. The probe index had been built without the
`normalize=stem_term` the store uses, so its vocabulary was a different object:
377 terms existed only in the probe, 204 only in the store (`agents` vs `agne`).
Any probe that compares per-term costs against the store has to replicate the
store's index configuration, or the two numbers are not the same quantity. The
earlier 25,888 / 272.2 / 8.8 figures are void.

**`PRAGMA data_version`, checked rather than assumed.** The incremental path is
only sound if a connection's own commit does not move `data_version`, or every
`add()` would look like a foreign write. Verified: same-connection commits leave
it unchanged; only another connection's commit moves it.

**Second cold start found while measuring this.** The first search in a *fresh*
process cost 426 ms even with the incremental index in place, and a profile
pointed at `jieba.posseg` -- which looks exactly like a rebuild that should not
be happening, and is not. `import jieba.posseg` builds its word/tag table on
first use, after jieba's main dictionary was already loaded at store open. Three
fresh processes: 387.9 / 405.4 / 413.0 ms for the import alone, on top of
789.9 / 799.2 / 809.8 ms for the main dict. (cProfile reported 790 ms for that
import and blamed `load_word_tag`'s 349,046 byte decodes; that is profiler
accounting over a C-level loop, not the import's wall cost.) The POS filter
cannot simply be dropped -- keep_rate falls from 0.875 to 0.325 (D-018) -- and
moving the import to module scope would pay it in every process that imports the
package, including ones that never search. It stays where it is, and now carries
a comment saying so, because the next person to profile a first query will
otherwise diagnose a rebuild.

**Rejected.**

- *Rebuild less often by coalescing writes (a timer, or N writes).* It converts a
  408 ms stall per read cycle into an unbounded one. The agent writes and then
  reads; "in a moment" is not a latency the caller can observe or bound.
- *Rebuild only the postings for the terms that changed.* Fails as stated above:
  every idf is a function of a changed `_n`, so the "changed terms" set is
  everything. Only the *stats* are genuinely separable from the walk, which is
  exactly the 11 ms that was deferred.
- *Incremental `_avgdl`.* Float drift versus the next full recomputation; ties
  are what make this store's ordering reproducible.
- *Build `_stats_stale` eagerly inside `batch()`.* 495 ms of identical arithmetic
  for 50 writes, before anyone asks a question.

**Verification.** 11 tests in `tests/test_incremental_index.py`; five mutations
all caught (`mut_incremental.py`): dropping the append, appending without bumping
`_n`, never clearing `_stats_stale`, skipping the idf recompute, and appending a
duplicate id. `bench.zh.e2e` unchanged at hit@1 0.9500 / hit@5 1.0000 /
hit@10 1.0000 / MRR 0.9613, abstention 12/19; `bench.zh.missing_terms_signal`
keep 0.875 / refuse 0.632; `bench.storage.probe` reports 13.3 ms for the
query after a write where HEAD reports 391.8. Test suite 503 passed.

## D-050 A correction patches one index entry instead of rebuilding the index

**Context.** D-046 removed the rebuild from the link *loop* and D-049 removed it
from `add()`, but both left the same peak standing: `supersede` closed by setting
`_dirty = True`, so the next search after a correction paid a whole-corpus walk.
D-046 called that "once, on the next search"; measured on a 2,930-row copy
(`supersede_cost.py`, median of 3, warm) it was the dominant cost in the
correct-a-then-ask cycle:

```
                                    first search after      steady state
supersede        0.5 ms                  368.8 ms              2.2 ms
unsupersede      0.2 ms                  375.9 ms              2.2 ms
```

The median of three hides this: the peak is a single sample and only shows up
when you read the per-round list (`['2.1', '2.4', '13.4']`), which is why the
probe prints both.

**Decision.** `BM25.set_document(doc_id, tokens) -> bool` rewrites one row's
postings, document length and df in place. `supersede` calls it for the
*replacement* -- the only row whose vocabulary moves -- and sets `_dirty` only
if the patch declines. `unsupersede` does not touch the index at all: clearing
`superseded_by` changes no tokens, and visibility is recovered by the chain
walk in `search`, which reads `_by_id`.

After: `supersede 0.6 ms`, `unsupersede 0.1 ms`, first search after either
`2.4 / 2.2 ms` -- the peak is gone rather than deferred.

Two details that look like they should not matter and do:

- **`_df` is a document count, not a term frequency.** The obvious implementation
  ("add the tf difference") reports df = 2 for a term present in one document.
  Every idf is then wrong while every query still returns a plausible ranking.
  Decrement by one when a term leaves, increment by one when it arrives, and
  delete the key at zero.
- **`_pair_postings` stores one entry per (document, pair), not per occurrence.**
  So the update is a set difference, `old_pairs - new_pairs` and
  `new_pairs - old_pairs`, not a count adjustment. The `search`-side proximity
  bonus counts positions from `_seqs`, separately.

**Why the patch may decline, and why that is not a hole.** `set_document`
returns False when the id is unknown, or when `phrase_bonus > 0.0` and
`len(_seqs) != _n`. The second is real: the old token sequence lives only in
`_seqs`, so the old phrase pairs cannot be retracted without it, and leaving them
behind would accumulate phantom adjacency across corrections. Declining puts the
store back on the deferred rebuild, which is correct and merely slow -- the same
fallback D-049 uses. Left dirty stays dirty on purpose: an index missing rows
that a single-row patch cannot add back is not repaired by patching one row.

**Two test traps hit here, both of which left green tests over untested code.**

1. *Counting `_reload` during the link loop proves nothing.* `supersede` enters
   through `_ensure_chain_fresh`, which never reads `_dirty`; a mutation that
   reinstated `_dirty = True` left `test_a_run_of_supersedes_rebuilds_at_most_once`
   green, because 50 links cost 0 rebuilds either way. The flag only becomes a
   rebuild at the next *read*, so the read has to sit inside the counted window.
2. *A search-based assertion cannot see coverage.* `search` redirects a hit on a
   superseded memory to its replacement (D-027), so querying the old wording
   returns the new row whether or not the new row's index entry ever received
   that wording. Deleting the `set_document` call left that assertion green.
   D-045 is about coverage -- the replacement being findable by the old words on
   its own -- so the test now asserts the term is in `_postings` for the
   replacement's row index, not that a query finds it.

Both were found by mutation, not by review. D-042 recorded the same lesson for
proximity; it applies to every new assertion.

**Verification.** `set_document` is checked against a full `index_tokens` rebuild
on the same vocabulary: 4 seeds x 4 configurations, comparing `_df`, `_lens`,
`_postings`, `_seqs`, `_pair_postings` and the scores of 10 queries
(`verify_set_document.py`, `RESULT: PASS`; the `phrase=0.3 / proximity=0.0`
configuration declines by design, since there is no sequence cache). 10 mutations
against `set_document` all caught (`mut_set_document.py`), including the two that
survived the first draft of the tests -- df adjusted by tf, and a stale tf on a
shared term. 2 mutations against the `supersede` wiring all caught
(`mut_supersede_dirty.py`): reinstating `_dirty = True`, and patching nothing.
`bench.zh.e2e` unchanged at hit@1 0.9500 / hit@5 1.0000 / hit@10 1.0000 /
MRR 0.9613; `missing_terms_signal` keep 0.875 / refuse 0.632. Test suite 512
passed.

**Rejected.**

- *Rebuild on the read and accept it as "once".* It is once per correction, paid
  on the next question -- exactly the cycle a memory store exists to keep short.
- *Patch the index by removing the old row and appending a new one.* Appending
  needs a new row index and would grow `_order`/`_lens` per correction. Rewriting
  in place keeps the id stable, which is what `_by_id` and the chain depend on.
- *Retract old phrase pairs by re-tokenising the old text from SQLite.* The store
  keeps tokens, not the segmentation that produced them; re-running jieba to
  rebuild a pair set is a correctness guess, and the indices must agree exactly.

## D-051 A link is not a rebuild, and the comment that said it was had to go

**Context.** `link()` -- the one that adds neighbour ids to a memory's `refs`
column -- closed with `self._dirty = True`. Its opening line is
`self._ensure_fresh()`, so in a run of links each call turned the previous
call's flag into a whole-corpus rebuild on entry:

```
20 links -> 19 rebuilds
50 links -> 49 rebuilds
120 links -> 119 rebuilds
```

Cost in the corpus size, quadratic over a run -- the same shape D-046 removed
from `supersede` and D-050 removed from the replacement's terms.

**Decision.** Drop the flag; patch `_by_id` instead. `refs` is not a ranking
signal -- `_with_refs` decides *which rows follow a hit*, and `search` then
filters those by tag, kind and window -- so no score moves and the index owes
the link nothing. With the patch, the same three runs cost 0, 0, 0 rebuilds,
and the expansion returns the same 19/49/119 linked ids as before. The patch
goes through `_patch`, not an assignment to `_by_id`: `_by_session` holds the
same object (D-048).

**The claim that was wrong.** The change first landed with a comment saying
that without the patch `search(expand_refs=True)` "kept returning the neighbours
from before the link until something else forced a reload". Measured: that
symptom does not exist. Every read path opens with `_ensure_fresh()` -- `link`
itself and `search` both -- so a dirty index was refreshed before anything was
answered, and `expand_refs` was always correct. Mutation-tested: setting
`_dirty = True` back, with the same `_by_id` patch, left `TestRefs`'s seven
cases green.

So the honest description is a *cost* bug, not a *staleness* bug. It paid a
rebuild to become correct, once per call.

**Why this is the third time.** D-042, D-048 and D-050 each end on the same
lesson: a green test over an unexercised branch is not evidence. This one is
sharper -- a *prose* claim about what a test protects is not evidence either.
The mutation is what established the real defect, and it also established that
the fix was worth keeping, just for a different reason than advertised.

**Measured.** `tests/test_link_cost.py`, four cases, each observed failing
first:

- *The charge.* 49 links and one read must cost 0 rebuilds. Counting the loop
  alone proves nothing -- `link` enters through `_ensure_fresh`, which turns the
  flag into a rebuild at the *start* of the next call, so a standalone loop
  measures N-1 and a loop of one measures 0. The trailing read is what makes
  the last flag observable.
- *The expansion still sees the link.* Cheapness must not be bought with a
  stale row; this one is what the `_by_id` patch is actually for.
- *A second link extends the same row.* `current + fresh` must start from the
  patched value.
- *The patch does not split the two views.* D-048's failure applied to `refs`:
  `_by_id[a] is _by_session["s1"][0]` must still hold.

Mutation-checked with three variants -- dirtying instead of patching, neither,
and patching `_by_id` only -- and all three turn the suite red. Retrieval
unchanged: hit@1 0.9500 / hit@5 1.0000 / hit@10 1.0000 / MRR 0.9613, abstention
12/19, 516 tests pass.

**Rejected.**

- *Keep both the patch and the flag.* The patch makes the flag redundant for
  correctness and harmful for cost; keeping it is paying the rebuild for
  nothing.
- *Guard the flag with "only dirty if not already dirty".* That is what already
  happens -- the rebuild lands on the next call, once -- but "once" is still
  once per *run* of links, which is the number that was wrong.

## D-052 idf is a function of the query, so compute it per query

D-049 through D-051 removed three rebuilds from the write path but left one
corpus-wide table being rebuilt lazily: `_touch_stats` recomputed idf for the
whole vocabulary on the first query after any write. It was kept on the
argument that "every idf contains `_n`, so one more document moves all of them"
-- true, and irrelevant.

**Measured.** 2,978-row copy of the real store, 31,133 terms. A steady-state
search is 3.11 ms (median of five). The first query after one append paid
12.66 ms, and `_touch_stats` alone was that whole number:

```
avgdl (sum of stored lens)             0.02 ms
idf over full vocab (dict + log)      11.45 ms
fuzzy_vocab comprehension              2.08 ms
idf for 10 terms (a real query)        0.40 ms
```

The last line is the whole point: a query names about ten terms out of 31,133.
Computing the other 31,123 is 11.45 ms spent to answer a question nobody asked,
once per write.

**Decision.** `_idf` becomes a cache filled on demand. `index_tokens` leaves it
empty; `add_document` and `set_document` empty it (they already set
`_stats_stale`); `_touch_stats` keeps `_avgdl` and `_fuzzy_vocab` and no longer
touches idf. `_idf_of(term)` computes one value and memoises it, flushing the
stale flag itself so a caller that never went through `search` cannot read a
value describing the previous corpus size. `search` builds one dict for its own
query terms and the scoring loop does a plain lookup.

**Result.** `_touch_stats` 12.66 ms -> 2.05-2.18 ms across five runs of the
same probe, and the idf part no longer scales with vocabulary size. The
`_fuzzy_vocab` comprehension is still there and still O(vocabulary) -- D-053
removes it. First query after a
write: 5.18-5.80 ms against a 2.97-3.17 ms steady state (median of three
independent trials per run, five runs), a 1.73-1.82x gap where the same code
previously paid `12.66 + ~3.1` for that first query. One query fills 2 of
31,133 idf entries.

The spread is reported rather than the best run because a few-percent wobble is
normal on this machine, and a single quoted point invites the next reader to
read that wobble as a regression. What does not wobble is the shape:
`_touch_stats` is now a sum over stored lengths and a df comprehension, both
O(rows) and neither O(vocabulary).

Ranking is unchanged, and that is checked rather than assumed. 289 queries over
the same 2,978 rows, incremental maintenance against a full `_reload()`:
`ranked lists differing: 0`. Chinese benchmark identical at hit@1 0.9500 /
hit@5 1.0000 / hit@10 1.0000 / MRR 0.9613, abstention 12/19; PMB 42/43 74/77.

**Rejected: splitting the logarithm.** The obvious way to make every entry
updatable in O(1) is `log(1 + (N - df + 0.5) / (df + 0.5))` ==
`log(N + 1) - log(df + 0.5)`, which separates the corpus term from the df term
and would let `_n` move without touching df-dependent parts. Checked on 15,107
(N, df) pairs over 212 distinct df values:

```
bit-identical: 8451   differing: 6656   worst absolute difference: 3.553e-15
```

44% of entries move in the last bits. Ties in this index are broken by insertion
order, so a last-bit flip reorders candidates -- the same class of defect that
made uuid tie-breaking unacceptable. The formula stays exactly as it was, and
only the *when* changed.

**Tests.** `TestIdfIsComputedOnDemand` in `tests/test_incremental_index.py`,
three cases, each observed failing before the implementation changed:

- *indexing does not build the table.* Failed with `Left contains 51 more items`
  against `_idf == {}`.
- *a refresh after a replacement touches only query terms.* Failed with
  `assert 203 <= 4`.
- *a lazy value equals the full recomputation.* Passed before the change --
  deliberately, because it pins equivalence and not laziness. It is what would
  catch the rejected split if someone reintroduced it.

The probes behind these numbers are local scratch and are not committed:
`stats_cost_probe.py`, `stats_breakdown_probe.py`, `stats_after_probe.py`,
`idf_split_probe.py`, `index_equiv_probe.py`.

## D-053 the fuzzy table is built on first use, not on every write

D-052 removed the idf walk from `_touch_stats` and claimed the refresh "no longer
scales with vocabulary size". Half true: the `_fuzzy_vocab` comprehension stayed,
and it is the same shape of walk -- `for term, df in self._df.items()` filtered
down to 2,114 ASCII words. `BM25`'s `fuzzy` defaults to `False`, but `store.py`
constructs its index with `fuzzy=True`, so the production write path paid it
after every append.

**Measured.** 2,979-row copy of the real store, 31,191 terms. `_touch_stats`
whole is 2.07-2.11 ms (median of five), and the fuzzy comprehension alone is
2.06-2.11 ms of that. The `_avgdl` sum that remains is 0.01 ms.

**Who reads the table.** `_expand` is the only consumer, and it walks the table
for a term only after passing four guards: the term must be absent from `_df`,
at least six characters, ASCII, and alphabetic. A Chinese query word fails the
ASCII guard. Three real Chinese queries from this store -- "中文查询为什么搜不到记忆",
"这个项目当初为什么选 SQLite", "上次说的那个性能问题怎么修的" -- contribute 5, 5 and 8
terms respectively, and **0** of those terms reach the walk. Every write was
paying 2 ms to build a table the next query would not read.

**Decision.** `_fuzzy_vocab` becomes `None` until something asks for it.
`_touch_stats` and `index_tokens` set it to `None` rather than build it;
`_fuzzy_candidates()` builds it once and keeps it until the next write clears
it. `None` means "not built" and `{}` means "built, and the corpus has no
candidates" -- the distinction matters, because `_expand` must not mistake the
first for the second and silently drop the whole correction path. The guard in
`_expand` moved from `if not self._fuzzy_vocab` (which would have treated `None`
as "nothing to do") to `if not self.fuzzy`.

**Result.** `_touch_stats` 2.08 ms -> 0.01 ms. First query after one append:
3.10 ms against a 3.05 ms steady state, a 1.02x gap where D-052 measured
1.73-1.82x. A Chinese query leaves `_fuzzy_vocab` as `None` after the call, which
is the whole point.

**Equivalence is checked, not assumed.** For the same 2,978 rows, first-use
build against an eager build with identical parameters: keys, values and
iteration order all identical, 2,114 entries. Six misspellings through both
paths, lazy == eager on every one:

```
retreival -> retrieval   databse -> database    memoires -> (nothing)
campign   -> (nothing)   memoriess -> (nothing)  databeses -> (nothing)
```

`memoires` expands to nothing in both, and that is correct rather than a gap:
production builds the index with `normalize=stem_term`, so the corpus holds
`memory` (df 54) and never `memories`. The first version of this probe compared
against an identity-normalised index and reported a disagreement here; the
probe was wrong, the code was right. Worth writing down, because "lazy build
disagrees with eager build" is exactly the shape of a real defect and the cheap
explanation happened to be the true one.

Two properties beyond the probe: incremental maintenance stays rank-identical to
a full rebuild (289 queries, `ranked lists differing: 0`), and an empty corpus
yields `_fuzzy_candidates() == {}` with `_expand` a clean no-op -- the case that
would break if `None` and `{}` were conflated.

Ranking unchanged: Chinese benchmark hit@1 0.9500 / hit@5 1.0000 / hit@10 1.0000
/ MRR 0.9613, abstention 12/19; PMB 42/43 74/77. 528 tests pass.

**Tests.** `TestFuzzyVocabularyIsBuiltOnFirstUse` in
`tests/test_incremental_index.py`, six cases. They pin *when the table exists*,
not milliseconds: a timing bound would pass on a fast machine with the eager
build still in place.

- *indexing leaves the table unbuilt* -- `index_tokens` ends with `None`.
- *a Chinese query does not build it* -- the path the deferral saves.
- *a misspelling still expands* -- deferral must not amputate the correction
  path it defers.
- *a write drops a built table* -- a stale table is a wrong answer.
- *an empty corpus differs from an unbuilt table* -- `None` vs `{}`.
- *first use equals an eager build* -- pins equivalence, not laziness; it is
  what would catch a deferral that dropped a term or mixed the filters.

`TestFuzzyOffNeverBuildsTheTable` adds three more, and they exist because the
first version of the guard was ambiguous about *what* it read. `_expand` now
checks `self.fuzzy`; it used to check `self._fuzzy_vocab`, which coincidentally
behaves the same on a fresh index (both falsy) and diverges once anything has
built the table. `store.py` builds with `fuzzy=True` and the benchmarks build
bare `BM25()`, so the non-fuzzy case is real, not hypothetical:

- *a bare index does not expand or build* -- every guard the walk needs is
  satisfied by 'retreival', so only the flag can stop it, and the table must
  still be `None` afterwards.
- *a bare index does not expand even with a built table* -- the case that
  actually separates flag from state. Mutating the guard back to
  `if not self._fuzzy_vocab` turned exactly this one (plus the two older
  expansion cases) red; restored, it is green.
- *a bare index invents no correction in results* -- the observable half,
  through `search`, with the default `query_fn`. An earlier draft passed
  `query_fn=lambda t: t`, which returns a *string* and makes `search` iterate it
  character by character; the empty result looked like fuzzy behaviour and was
  a bad test. That one cost a red run and is written down so the next reader
  does not repeat the misreading.

Five of the six original cases were observed failing before the fix: restoring the eager build
at all four sites (`index_tokens`, `_touch_stats`, and the two invalidation
lines) turned
`test_indexing_leaves_the_table_unbuilt`,
`test_a_chinese_query_does_not_build_the_table`,
`test_a_misspelled_word_builds_the_table_and_still_expands`,
`test_a_write_drops_a_table_that_was_already_built` and
`test_an_empty_corpus_is_not_the_same_as_an_unbuilt_table` red, and left only
the equivalence case green. The first attempt restored `_touch_stats` alone and
turned exactly one test red -- the `index_tokens` path had already reset
`_stats_stale`, so the query never reached `_touch_stats`. That is worth
recording: a partial mutation looks like a weak test suite when it is a weak
mutation.

**Probes are local scratch and not committed**: `d053_verify_probe.py`,
`d053_keys_probe.py`, `stats_after_probe.py`, `d053_mutation_probe.py` (the
red/green check above).

## D-054 A second axis: when the store believed it, not just when it was true

**Context.** D-047 gave a fact a validity window and answered "what was true in
March". That is one axis. It cannot answer a question a caller auditing its own
history actually asks:

```
2026-01-15  deploy target is 192.0.2.10      (true, and believed)
2026-06-01  deploy moved to 198.51.100.7     (true from here on)
2026-08-10  the change is finally recorded   (believed from here on)

search("deploy target", as_of="2026-07-01")
```

July was an instant when the world had already changed and this store did not
know it. On the valid axis alone the answer is June's fact, which nobody had
heard of yet -- a confident, dated, wrong answer with no field saying so. The
valid window knows when something became true; nothing knew when the store
learned it, so "what did we believe in July" was unanswerable by construction.

**Decision.** Two more columns and one more argument, mirroring D-047.

- `memories.known_from TEXT NOT NULL DEFAULT ''` and `known_to TEXT`, backfilled
  from `created_at` on migration. An old row has exactly one claim about when it
  became known, and that is `created_at`; the migration opens the window there
  rather than failing to open.
- `add(..., known_from=None)` and `remember(..., known_from=None)` pass it
  through all three branches. `created_at` and `known_from` answer different
  questions: when the row was written and when the store started holding the
  belief. They coincide unless a correction is backdated.
- `search(..., known_as_of=None)`. It filters on
  `known_from <= known_as_of < known_to` and **composes with** `as_of` instead
  of replacing it: both given means the answer must have been both true and
  believed. Two dates, two questions, one AND.
- `supersede` closes the transaction window at the replacement's `known_from`,
  not at `_now()` and not at `valid_to`. Hearing about a change is a separate
  event from the change: told in August about a June change, the store kept
  trusting the old fact until August. `unsupersede` reopens it.
- Half-open on this axis too, for the same reason as D-047: at the instant the
  belief switched, exactly one memory answers, not two.
- `_visible` gives the dates the same authority D-047 gave `as_of`: when either
  axis is supplied, `include_superseded` loses its vote. It describes *now*
  while the dates describe an instant, and letting "show me everything" widen a
  dated read to every era at once would answer a July question with June's
  belief -- the failure the axis exists to stop.
- An unparseable `known_*` counts as *believed*, matching `_in_window`'s refusal
  to convert a formatting mistake into data loss (D-018). A bad value reaching
  `add()` raises `ValueError` instead of being silently rewritten.

**Rejected.**

- *Reuse `valid_to`/`valid_from` for the transaction axis.* One pair cannot hold
  two independent facts. A fact backdated to January but recorded in August has
  `valid_from = January` and `known_from = August`; collapsing them picks one
  and silently answers the other question with it. That is not a loss of
  precision, it is a wrong answer that looks dated.
- *Alias `known_as_of` onto `as_of`.* Same collapse from the read side. It also
  cannot express the interesting case at all -- the belief vacuum between when
  something stopped being true and when the store found out.
- *Store both axes in the `tokens` column as tagged prefixes.* `tokens` is an
  index artefact, is rebuilt by `_touch_stats`, and is queried by the fuzzy
  table. Putting a date in it makes every index path a date parser and every
  date a candidate term.
- *Default `known_to` to `_now()` when superseding.* `_now()` is when the
  supersede call ran, which is a statement about the caller's clock, not about
  when the belief changed. The replacement's `known_from` is the instant the new
  belief was recorded, so it is the one that closes the old one.
- *Let a model decide when the store learned something.* Rule 2 in AGENTS.md.
  A caller that knows the date passes it; one that does not gets `created_at`,
  which is honest about what is known.
- *Give `known_as_of` precedence over `as_of` when both are present.* Both are
  constraints, not alternatives. AND is the only composition that answers
  "what was both true and believed then".

**Measured.** `tests/test_bitemporal.py` grew from 20 to 33 cases on this axis
(the 13 `known_*` cases, written before the implementation and each observed
failing first), plus `tests/test_mcp_server.py::TestBitemporalThroughTools` and
`tests/test_cli.py` round trips through real subprocesses. Full suite 555 passed,
`ruff check` and `ruff format --check` clean on 98 files.

**The inverted belief window was found by attacking the code, not by reading it.**
`supersede` guarded the valid axis against `valid_to < valid_from` and did not
guard the transaction axis. A replacement recorded *before* the fact it replaces
was recorded therefore produced `[2026-08-01, 2026-02-01)` -- an empty window,
so the old belief answered no `known_as_of` at all, including the instant it was
actually held. It was reachable without any exotic input: two `b4a_remember`
calls with `valid_from` but no `known_from` default to `now()`, and an explicit
`known_to` earlier than that inverts the window. That is exactly how an existing
MCP test was written, so the guard turned it red -- the test had been asserting a
late belief while silently constructing an impossible one.
`test_a_belief_window_that_ends_before_it_starts_is_refused` and
`test_an_explicit_known_to_that_inverts_the_belief_is_refused` were added and
observed failing first; `test_supersede_takes_an_known_to` was corrected to state
its `known_from` values, because "the belief outlives the era" is only a
meaningful claim when the belief started before the era ended.

Retrieval was not supposed to move and did not, digit for digit:

```
zh e2e        hit@1 0.9500  hit@5 1.0000  hit@10 1.0000  MRR 0.9613
zh abstention 12/19 surface a missing term
missing_terms keep 0.875   refuse 0.632   (identical to the D-047 baseline)
PMB           active 42/43   total 74/77  (identical)
```

That is the point: a second date axis must not reorder anything when no date is
asked for. A number that moved here would have meant the default read was
consulting a window it was never given.

**The note had to split, and a test was the only thing that proved it.** With
only `known_as_of` supplied and an empty result, the old wording reported "no
session shares any term with the query" -- a word that was in the corpus the
whole time, just not believed yet. That is D-018's failure class wearing a
second date. `_empty_note` now takes both dates and returns four sentences:
`corpus_missing` first (it outranks both dates, being a fact about every era),
then both axes, then `as_of` alone, then `known_as_of` alone. The test
`test_an_empty_known_as_of_result_names_the_right_cause` was written first and
failed with `assert 'shares any term' not in 'no session ...th the query'`.

**A test that could not fail was added to, and then made able to fail.**
D-047's last entry is the one worth repeating: the `as_of` guard in
`_with_refs` passed 476 tests with the mutation applied, because refs are
expanded *after* ranking and no ordinary query reaches that path. The same
hazard existed here and the first cut of this feature had no test on the
transaction side of it either. `test_expand_refs_respects_the_belief_it_is_
asked_about` was written to reach it, and then verified the only way that
counts: `_with_refs` was changed to forward `as_of` and drop `known_as_of`,
the suite went red on exactly one case (`AssertionError:
['deploy runbook lives here'] == ['deploy runbook lives here', 'deploy target
is 192.0.2.10']`), and the line was restored. It asserts both directions at
once, because one read produces them together: the belief held in July is
dropped and the correction nobody had heard of yet leaks in.

**Probes are local scratch and not committed**: `d054_tests_probe.py`,
`d054_refs_probe.py` (the five-scenario walk through both axes on the refs
path), `d054_mutate_refs.py` (the red/green check above),
`d054_guard_probe.py`, `d054_note_mutation_probe.py` -- named rather than
pointed at, following D-053.

---

## D-055 Access counts are benchmark traffic, and the weight mapping cannot see one retrieval

**Context.** Asked what the project still needs, the honest answer is a list of
capabilities README marks Not built. Before choosing one, I tried to measure how
much the existing weight machinery (`reinforce`, `decay`, `prune_by_weight`,
enabled in D-029) would actually do on the store this machine runs, rather than
argue from the fixtures. The first probe reported one number for all 2999 rows and
I nearly wrote it down as usage. It was wrong twice, and both errors are worth
keeping.

**Error 1: the corpus is two corpora.** 2893 of 2999 rows carry a `session_id`
beginning `fib:` -- they are the imported nmem history (`bench/nmem/import_to_b4a.py`).
Only 106 rows are sessions b4a wrote itself. Measured separately:

```
group     rows   sum(accesses)   max   non-zero   ==1
fib       2893          22069    723       1806    181
live       106            261     11         83     20
```

The `fib` total is the tell. `bench.real.probe` defaults to `--limit 300` and
`MemoryStore.search` credits every hit (`store.py:1364`), so one run adds at most
300. 22069 / 300 is 73.56 -- not an integer, so this is many invocations at
possibly different `--limit` values, not a person asking 22069 questions. A row
with 723 accesses was retrieved as filler by leave-one-out queries, not needed
723 times.

**Error 2: the live group is not clean either.** I first treated the 106 rows as
ground truth because 83 of them were retrieved. They are the agent's own work
notes, but nothing records *which caller* bumped the counter, so counts from real
recall and counts from this repository's own probes against the live store are
indistinguishable after the fact. 261 accesses across 106 rows, max 11, 23 never
retrieved. That is a usable signal about *this* store; it is not a ground truth
about usefulness, and it must not be quoted as one.

**The finding that matters for the mechanism.** `weight` on all 2999 rows is
still the untouched default 0.5 -- the count has accumulated for weeks and the
weight has never moved, because nothing calls `reinforce` (see below). Projecting
the D-029 mapping (`weight = min(1.0, 0.5 + 0.03 * accesses)`) onto the live group:

```
floor   deleted   kept   kept%   ever-retrieved kept%   text deleted%
0.55       43      63    59.4%                 75.9%            41.3%
0.60       77      29    27.4%                 34.9%            75.6%
0.65       91      15    14.2%                 18.1%            88.5%
```

At floor 0.55 the 43 deleted rows are exactly the 23 never-retrieved plus the 20
retrieved once. One retrieval maps to 0.53, which is below 0.55, so **a memory
used exactly once is below that floor**. That is not a data problem; it is a
mapping and a floor disagreeing. `delta=0.03` needs five retrievals to cross
0.65, while any floor above 0.53 treats a single hit as disuse.

**The same 0.53 is read as "promoted" by search.** `_blend_weights` treats 0.5
as neutral and scales a hit by `1.0 + weight_blend * (weight / 0.5 - 1.0)`, so
0.53 is a *boost* there and a *candidate for deletion* at floor 0.55. One number,
two opposite readings, and nothing in the code reconciles them. That is a
parameter problem worth fixing before either surface is exposed, not something
to ship and document.

**The shipped defaults look more forgiving and behave worse.** `prune_by_weight`
defaults to `floor=0.05` and `decay` to `factor=0.95`. Measured on 150 rows at
0.5 (never retrieved) plus 150 reinforced once to 0.53, then `decay(factor=0.95)`
n times and a dry-run at the default floor:

```
decay runs   never-retrieved w   once-retrieved w   deleted never   deleted once
    0              0.5               0.53             0/150           0/150
    5            0.3869             0.4101            0/150           0/150
   44            0.0523             0.0555            0/150           0/150
   45            0.0497             0.0527          150/150           0/150
   46            0.0472             0.0501          150/150           0/150
   47            0.0449             0.0476          150/150         150/150
   50            0.0385             0.0408          150/150         150/150
```

(The 47 row is the arithmetic `0.53 * 0.95**47 = 0.047565`; the table was
cross-checked against `MemoryStore.decay` itself, which produced the same value
to SQLite's full float precision.)

So the distinction the method exists for -- forget what was never used, keep
what was -- does work, and it works for exactly two decay runs: 45 and 46.
Before 45 nothing is deleted; from 47 everything is, retrieved or not. The whole
useful life of weight-based pruning at defaults is two decay calls wide, and
reinforcing once buys a memory exactly two extra passes.

And that window is empty on the live store: `stored_weight` is 0.5 on all 2999
rows because `reinforce` has never run, so no row is ever in the right-hand
column. There, 45 decay calls followed by the default prune deletes everything
and 44 deletes nothing -- the two positions of a footgun with no setting in
between.

This does not make the machinery wrong, it makes it incomplete: `weight` only
means anything if `reinforce` runs on the retrieval path, and today nothing calls
it. Wiring `decay`/`prune_by_weight` to a CLI without also wiring `reinforce`
would ship the position that deletes the store.

D-030's headline, "by weight keeps every memory that was ever retrieved", holds
only because that experiment replayed nmem `frequency` values up to the dozens;
it does not transfer to a store whose typical count is 1 and whose weight is
never updated.

**What this does not establish.** No A/B was run against real recall, because no
record exists to compare against. `deleted_with_duplicate_text` is 0 on the live
group and 931-940 on the imported one, so nearly a third of what weight-pruning
would delete from the imported corpus is text that exists elsewhere in it -- the
import duplicated heavily. That was not the question being asked and is
recorded only so nobody mistakes the deletion count for unique knowledge lost.

**The reason none of this could have been observed before.** `reinforce`, `decay`,
`prune_by_weight` and `duplicates_of` appear **zero times** in `cli.py` and
`mcp_server.py`. They are library methods with tests, not product capabilities.
An agent using b4a -- which is the only supported way to use it -- cannot reach
any of them. So "weight machinery exists" is true at the API layer and false at
the product layer, and the second is what a user experiences.

**Probes are local scratch and not committed.** `probe_fib_origin.py`,
`_live_source_probe.py` were deleted after use; the numbers above come from
`bench/real/weight_probe.py`, whose output is archived at
`bench/results/weight-probe.json`. The live-store names and one sample row are
not reproduced here: they contain account credentials archaeology and belong to
the user, not the repository.

## D-056 Forgetting ships with three guards, because the honest version wipes the store

**Context.** D-055 ended with a fork: wire `reinforce`/`decay`/`prune_by_weight`
into the product surface, or leave the weight machinery unreachable. Wiring it
without a guard ships the position D-055 measured -- 45 decay passes at the
default floor delete every row of a store where `reinforce` never ran, and 44
delete none. The user's constraint was blunt and correct: the forgetting feature
must not empty the library.

**Decision.** Three changes, each aimed at one measured failure, and the
destructive step is refused rather than merely documented.

1. **`decay` skips memories a search has returned (`protect_accessed=True`).**
   `_accesses()` reads the count straight from SQLite because `_annotate`
   deliberately does not touch the in-memory copy, so an in-memory read would see
   zero for every row. With the skip on, the 45-pass cliff disappears: a
   retrieved row keeps its weight, so the only row decay can drive below the floor
   is one nothing ever looked at. That is the one distinction the weight can
   actually support. `protect_accessed=False` restores the old uniform behaviour
   for anyone reproducing D-055.
2. **`prune_by_weight(max_fraction=0.5)` refuses a bulk deletion.** Deleting more
   than half the store in one call now raises `ValueError` naming the count and
   the floor, instead of succeeding. A uniform store cannot reach that state
   through decay anymore (guard 1), so a bulk hit is evidence of a wrong floor, and
   the caller has to say so explicitly by raising `max_fraction` (CLI `--force`).
   `dry_run` never raises -- reporting that the next run *would* wipe the store is
   what a dry run is for.
3. **`reinforce` now runs on the retrieval path, behind `BRAIN4AGENT_REINFORCE=1`.**
   Without a caller, weight only ever goes down, which is why the live store sits
   at a uniform 0.5. `_annotate` raises weight by `REINFORCE_DELTA = 0.03` in the
   same transaction as the access count. It defaults **off** for one reason: every
   published benchmark number was measured with it off, and turning it on changes
   weights under the benchmarks' feet. The flag is the honest position -- the
   capability exists, the published numbers are not silently redefined.

**The small-store exemption.** The guard stands down below
`MIN_ROWS_FOR_GUARD = 10` rows. Without it, the one legitimate deletion on a
two-row store is 50% and gets refused, which makes the feature unusable exactly
where a user first tries it. The cliff the guard exists for needs a corpus large
enough to have uniform weights; a fresh store does not have one. This was found
by a test, not by reasoning: `test_prune_by_weight_is_a_dry_run_by_default` went
red with `refusing to delete 1 of 1 memories (100%)`.

**Why `max_fraction` and not a confirmation prompt.** The library has no terminal.
MCP tools have no second turn. A prompt would exist in the CLI and nowhere else,
so the guard lives where every caller passes through -- the store method -- and
the CLI's `--force` is the acknowledgement. `apply`/`--apply` defaults to false
everywhere for the same reason: the destructive half is irreversible.

**Evidence that the guards are reachable by tests, not just present.** Each guard
was reverted and the new tests re-run: removing the `MIN_ROWS_FOR_GUARD` exemption
reddens `test_forget_decayed_applies` (a one-row store cannot delete one row);
removing the `max_fraction` check reddens
`test_forget_decayed_refuses_to_empty_the_store` (12 rows, all deleted, no error);
removing the `protect_accessed` skip reddens
`test_forget_decayed_skips_what_search_used` (the retrieved row is gone after 45
passes with `apply`). The third test originally passed without `apply` -- it was
only dry-running and could not have deleted anything, which is the D-042 lesson
again: a green test that never reaches the code it claims to test.

**What this does not establish.** No retrieval-quality number moved: guard 3 is
off in every benchmark run, and guards 1-2 are write-path only. The CLI/MCP
surface now exists, but "the agent's memory gets better over time" is still
unmeasured -- there is no A/B on a store with a real access history, because the
live store's history is one of uniform zeroes (D-055). That experiment needs a
store that has run with `BRAIN4AGENT_REINFORCE=1` for long enough to have a
distribution, which no store has yet.

## D-057 Repetition is reported as groups of identical text, because similarity adds 36 rows

**Context.** "Cross-session aggregation" had no implementation and no shape. The
live store is 2999 memories across 2999 sessions -- one turn per session -- so
there is no session-level material to synthesise from. What a store like that
actually contains, measured by `bench/real/cluster_probe.py` on a copy, is
repetition: 86018 near-duplicate pairs, **every one of them across sessions and
none within one** (50099 exact text, 9982 at Jaccard >= 0.5, 25937 on the SimHash
collision band alone). The same sentence, written down again in a new session, is
the dominant structure. That is what a memory for an agent accumulates when the
agent keeps hitting the same problem.

**Decision.** Group memories whose text is identical after normalisation, and
report the groups. The key is `" ".join(content.lower().split())` -- lowercased
and whitespace-collapsed, nothing else. Superseded rows are excluded: a replaced
row is a candidate for being the same statement, not an example of one. Groups
are ordered largest first, ties by write order. CLI `duplicates` (`--min-size`,
`--limit`) and MCP `b4a_duplicates` both call the same
`store.duplicate_groups(*, min_size=2)`; the library method `duplicates_of` stays
the per-memory question and still has no surface of its own.

On the real store, **1013 of 2999 rows (33.8%) fall into 45 groups**, the largest
holding 140 copies across 140 sessions. One in three memories is a copy of
another memory.

**The richer answer was tested and rejected.** Similarity clustering was the
obvious stronger version -- SimHash near-duplicates cover 1049 rows (35.0%), and
the question was whether that catches repetition exact text misses. It adds
**36 rows**: 1049 against 1013. For an O(n^2) claim over the whole store, 1.2
percentage points does not buy a similarity threshold nobody can pick. The probe
archives both numbers, so the rejected version keeps its evidence.

**The topic-tag hypothesis was rejected too.** Rare terms (document frequency
<= 6) looked like free topic labels: 30866 of them, median session span 1.0, p90
3, max 6, with 8143 appearing in more than one session. But the widest buckets
are all numerals -- `002`, `1.5`, `133`, `234.22`, `2725380076`, `33`, `37`, `39`,
`49` -- each spread over 6 sessions. Numerals recur across unrelated turns, so
the tag they would produce names nothing. Grouping on exact text is what the
repetition actually supports.

**What this does not establish.** Nothing is merged and nothing is summarised.
The tool says the same sentence appears 140 times; whether those 140 are one fact
or 140 separate episodes is the caller's call (D-028), which is also why no
write-path deduplication is switched on. Topic-level aggregation still does not
exist: the rejected similarity pass is the closest evidence, and it is 36 rows.
Retrieval is untouched by this decision, and no benchmark number moved -- the
numbers here come from the real store, because that is where repetition lives.

## D-058 The commit guard exempted whole files, so its allowlist was a blind spot

**Context.** `tools/check_no_local_context.py` exists because three leaks
reached the published tree and a written rule stopped none of them (see its
module docstring). Its `ALLOW` docstring said exemptions were *"matched
against the whole path plus line, so be specific"*. The implementation was
`if path in ALLOW: return []` -- an exemption by **file**. Five files were on
that list: `.gitignore`, three `bench/nmem` files, and the guard itself. None
of them was ever scanned.

The cost showed up immediately. Adding a comment to `.gitignore` that named
the directory the promo material went to -- a drive-letter path, exactly what
the `machine-local path` rule refuses -- produced a clean commit. The hook
passed it because the *file* was exempt, and the docstring had promised the
*line* would be the unit.

A second bug hid underneath. `_scan_paths` handed `scan()` an absolute path
(`full.as_posix()`) while `ALLOW` and the self-exemption are keyed on
repo-relative names. Every entry was therefore dead on the `--scan-dir` and
`--scan-archive` code paths, which is what `release.yml` calls. The hook and
the release scan disagreed about the same tree, silently.

**Decision.** An exemption is now `(path, rule label, exact stripped line
text)`. Only that line is skipped; the rest of the file is still scanned.
`tools/check_no_local_context.py` keeps the one whole-file exemption, because
it necessarily contains every pattern as a literal -- exempting it line by line
would mean editing the exemption list every time a rule is added.

Exact text rather than a regex on purpose: a pattern that stops matching the
file after a refactor is a dead exemption nobody notices, and
`test_every_allow_entry_matches_the_line_it_claims` now fails when a listed
line no longer exists. `_scan_paths` resolves every path relative to `ROOT`
before keying it.

The check also moves into `test.yml`. It ran only in `release.yml`, at tag
time, so a leak could sit on `main` until the next release refused to
publish. The CI step runs `--scan-tracked` rather than `--scan-dir .`:
scanning the directory walks `.git` and whatever local state a developer has
(a private memory store, agent transcripts), so it fails on a clean checkout's
neighbours instead of on the code. `--scan-tracked` scans `git ls-files`,
which is exactly what would ship.

**Evidence that the tests reach the code.** Both fixes were reverted and the
new tests re-run:

- restoring `if path in [p for p, _, _ in ALLOW]: return []` reddens all five
  `test_an_allowlisted_file_is_still_scanned_elsewhere` cases -- one per
  previously exempt file;
- restoring `rel = full.as_posix()` reddens
  `test_the_ci_entry_point_is_clean` and
  `test_scan_paths_uses_repo_relative_names`, the latter reporting the
  `.neuralmemory/` line it should have exempted.

This is D-042's lesson again: the old guard had no tests at all, and a green
hook that never looked inside its own allowlist was indistinguishable from one
that did.

**What this does not establish.** The rule set is unchanged. A leak that
matches no pattern still passes; this fixes the exemption mechanism, not the
detector. `.git/hooks/pre-commit` still is not distributed by cloning and is
still bypassed by `--no-verify` -- CI is now the backstop, which is why the
CI step matters more than the local hook.

## D-059 The proactive-recall hook was silent because it was broken, not because it had nothing to say

**Context.** `integrations/hooks/recall-before-prompt.ps1` is the only shipped
way to make recall *proactive*. MCP is pull-only: a server cannot volunteer a
memory, so an agent sees one only when it decides to ask. The hook closes that
gap by running before the prompt reaches the model.

It read the prompt with `[Console]::In.ReadToEnd()`. Under the invocation its
own README shows -- `$prompt | powershell -File hook.ps1` -- that returns the
empty string. Measured on PowerShell 5.1: length 0 on every prompt. The script
then hit its own `if (-not $prompt) { exit 0 }` guard and exited.

**Why nobody noticed.** The hook's contract is *silent when nothing is
relevant*, and silence is the common case. A hook that cannot read its input
produces byte-for-byte the same output as a hook that read it, found nothing,
and correctly said nothing. There was no test, no log line distinguishing the
two, and the README described the behaviour as working. An ASCII prompt would
have worked if the guard had let it through -- the failure was universal, not
CJK-only, which is why the encoding notes already in the file did not help.

**Decision.** Read the raw standard-input stream:

```powershell
$stdin = [System.IO.StreamReader]::new(
    [System.Console]::OpenStandardInput(),
    [System.Text.Encoding]::UTF8
)
$prompt = $stdin.ReadToEnd()
```

Two other candidates were measured and both fail: `$input` / `Out-String` yields
the prompt with every CJK character already replaced by `?`
(`部署目录在哪` → `3f-3f-3f-3f-3f-3f`, unrecoverable), and `[Console]::In` is
the empty string that caused this.

**The part the script cannot fix.** The caller -> script hop is outside the
script. When the calling PowerShell's `$OutputEncoding` is ANSI, PowerShell
replaces CJK characters while filling the pipe, before any script code runs.
Measured: with the caller setting UTF-8 the hook receives the exact bytes
`e9-83-a8 e7-bd-b2 ...`; without it, `3f-3f-3f-3f-3f-3f`. So the README now
shows the two lines the caller must set, the script sets the same encoding for
its own hop to Python, and it exits early on U+FFFD rather than searching a
corrupted prompt. This is a documented limit of PowerShell-to-PowerShell
piping, not a bug to retry.

**Evidence.** End to end on a store holding one memory about `/opt/demo-app`:
the Chinese prompt `部署目录在哪` now returns the excerpt; before the fix it
returned nothing. An unrelated prompt (`quantum chromodynamics`) is still
silent, and a missing database still exits 0 without output.

The regression test that matters is `test_chinese_prompt_reaches_the_store`.
Reverting to `[Console]::In.ReadToEnd()` reddens it, while
`test_ascii_prompt_still_works` stays green -- the asymmetry is the whole
reason this survived. The test invokes a child `powershell -File`, not `&` in
process, because only the child form has the real pipe.

**What this does not establish.** Whether the hook helps an agent is still
unmeasured; proving it would need a task where the prompt alone lacks context
that the store has. The hook now does what its documentation says, which is a
lower bar than "proactive recall works" and the only one this change clears.

## D-060 Forgetting is an index operation, not a destruction

**Context.** Every delete path in the store was final. `prune`,
`prune_by_weight` and `forget_session` each issued a bare `DELETE`, and
`prune_by_weight` said so in its own docstring: *"Deleting is irreversible and
this is the kind of operation that should be looked at once before it runs."*

D-055 and D-056 had already added three guards, all of them aimed at the moment
*before* a delete: a dry run by default, a refusal above half the store, and a
skip for anything a search had returned. Those answer "should this run". None
answers "I ran it and it was wrong" -- and D-022 is explicit that recovering a
noisy corpus needs deleting 95% of it, so the wrong run is not a hypothetical.

The README listed this as the missing piece under "Not built: recovering after
forgetting".

**Decision.** A `graveyard` table, written in the same transaction as the delete.

The row's original id, session, role, content, timestamps, tokens, tags, weight,
access count and both bitemporal windows are copied verbatim, plus `deleted_at`
and `reason` (`prune`, `prune_by_weight`, `forget_session`). The DELETE follows
inside the same `with self._db:` block, so there is no window where a crash
leaves a row removed but unarchived.

`grave` / `b4a_grave` lists what went, newest first. `restore` / `b4a_restore`
takes one session id or one memory id and reinserts the row.

**Why a side table and not a soft-delete flag.** A `deleted` column on
`memories` would have been less code, and wrong: every read path -- the BM25
index build, `sessions`, `stats`, `duplicate_groups`, the corpus_missing
computation -- would have to learn to filter it, and one that forgot would
resurrect a deleted memory. Missing a filter in a table nobody queries is
invisible; missing it in `memories` is a correctness bug in retrieval. The
graveyard is only read when someone asks for it.

**Why `restore` reuses the id.** A restored memory with a new id would silently
dangle every reference to the old one -- `superseded_by` chains, `refs` edges,
and any id a caller kept from an earlier `b4a_recall`. It would also reset
`accesses` and `weight` to defaults, so a memory that had earned reinforcement
would come back indistinguishable from one never used. The tests assert id,
`created_at`, weight, access count and tags all survive the round trip.

**Idempotence.** Restoring twice returns 1 then 0, not an error: "already live"
is not a failure. Re-deleting a restored row replaces its graveyard entry rather
than adding a second one, so one memory cannot accumulate a history of identical
tombstones.

**What this costs.** The bytes of a deleted row stay on disk until someone drops
the table. That is the trade: the store already indexes only what is live, and
`VACUUM` after a large prune is the caller's decision, not something a library
should do behind them. There is no expiry -- a `graveyard` retention policy
would need a number nobody has measured.

**Evidence.** 18 tests in `tests/test_graveyard.py`. Removing the `_archive`
call from `forget_session` alone reddens 11 of them, including
`test_restored_memory_is_searchable_again`, `test_restore_keeps_the_history` and
the CLI round trip -- so the tests reach the archive, not just the restore
wrapper. `dry_run` and a guard-refused prune are both asserted to leave the
graveyard empty: reporting a deletion must not record one.

No retrieval number moved. hit@1 0.9500 / MRR 0.9613 (Chinese), LoCoMo 0.7054 /
0.7921, PMB 42/43 and 74/77 -- identical to the baseline. The change adds a
table and a write inside an existing transaction; it does not touch the index,
the tokenizer or the scoring path.

## D-061 The graveyard needed a ceiling and an honest clock

**Context.** D-060 made every delete reversible by archiving the row first. Two
problems showed up as soon as it was used rather than tested, and both were
found by measuring, not by reading the code.

**First: nothing bounded the archive.** A `prune` of 200 rows left 190
tombstones and the store kept every one. That is not a feature, it is the same
bytes moved sideways, and a user who prunes on a schedule pays for it forever.

**Second: `stats` did not mention them.** Delete two memories and the CLI said
`turns 0 / sessions 0` with no hint that the desk drawer was full. A store that
counts only live rows reads as empty while the disk disagrees.

**Decision on the cap.** A fixed `GRAVEYARD_CAP = 1000`, expiring oldest first.
Two other formulas were implemented and both were wrong in a way that only a
measurement revealed:

- *A multiple of the current live count.* Prune 100 rows down to 1 and the cap
  becomes `max(2, 10) = 10`, so 89 of the tombstones the prune just made are
  immediately expired -- the undo D-060 exists for is refused exactly when it is
  needed. Measured, not assumed.
- *A multiple of the high-water mark.* This looks like the fix and is worse: each
  prune raises the mark, the mark raises the cap, and nothing ever expires.
  Measured over three rounds: 100 rows -> 99 tombstones -> cap 200 -> 199
  tombstones -> cap 602. The ceiling chased the archive.

A constant has no such failure mode. 1000 is sized from the real store: 3014
rows at 146 characters, 3.8 MB, so the ceiling is roughly 1.3 MB of tombstones --
enough to undo one mistaken bulk delete of a normal store, small enough to be
bounded.

**Decision on the clock.** `grave` returns newest first. The tombstone timestamp
has second precision and one prune writes every row in the same second, so the
ordering key had to be a monotonic sequence: `seq INTEGER PRIMARY KEY
AUTOINCREMENT`. `AUTOINCREMENT` specifically, not a bare `INTEGER PRIMARY KEY`:
SQLite reuses a freed rowid, and a row that is restored and deleted again must
sort as the newest, not inherit an old slot. Measured -- with plain rowid, a
re-archived row landed at position 49 of 49 rather than last by recency.

**The bug this exposed.** The first implementation inserted tombstones in the
order `_archive` received its params. `prune` builds its drop list newest-session
first, so a batch of tombstones was written oldest-first and `grave` reported the
oldest deletion in the batch as the newest. The fix is to collect every row
across all params and sort once by the source table's `rowid` -- the write order
of the memories themselves -- before inserting. This is the third time in this
decision that a plausible ordering was wrong; the archive's recency is a fact
about insertion, and only an explicit sort makes it one.

**Evidence.** `tests/test_graveyard.py` gains a `TestCap` class: growth stops at
the cap over 25 prune rounds, the newest tombstones survive, the recent batch is
still restorable, the expired batch is not, the cap holds after reopening the
database, and one batch comes back in true reverse-write order (s4, s3, s2, s1,
s0). `test_stats_reports_archived_rows` asserts the count moves 0 -> 1 -> 0
across delete and restore.

No retrieval number moved: hit@1 0.9500 / MRR 0.9613, PMB 42/43 and 74/77.
638 tests pass. The archive is write-path only.

**What this does not establish.** 1000 is not measured as the right number, only
as a bounded one -- the same honesty D-055 records about the decay factor. A
store with much shorter memories could afford a larger archive, and one with
very long ones should probably use a smaller cap than the constant allows.

## D-062 The tool-list check only read English, so three translations drifted

**Context.** Two commits before this one, `tests/test_docs_tool_list.py` was
written because the MCP tool list had drifted once already. It read four
documents: the English README, `FOR_AGENTS.md`, `integrations/README.md`, and
the skill. That list looks complete, and it was not.

`b4a_grave` and `b4a_restore` shipped in 0.3.0. The English README was updated.
`README.zh-CN.md`, `README.ja.md` and `README.ko.md` each still said "ten
tools" and listed ten, because the test never opened them. Measured: all three
were two tools behind, and the gap had survived a release.

The same round turned up two more stale statements that no test could have
caught, because they are prose rather than lists:

- `AGENTS.md` still said `graveyard` had no expiry and no compaction, which
  D-061 had just made false -- it now caps at 1000 and expires oldest first.
- The three translated capability tables described forgetting without the undo
  path D-060 added, so a reader of those pages was told deletion is final.

**Decision.** Three changes, each aimed at the failure it actually had.

1. **Every README is checked, and the set is discovered, not hand-listed.**
   `TOOL_LISTING_DOCS` now includes the three translations, and
   `test_every_readme_is_covered` globs `README*.md` and fails if any file on
   disk is not in the list. A hand-kept list is exactly what failed here: it was
   correct the day it was written and silently incomplete the day a translation
   was added. `test_the_listed_documents_all_exist` covers the opposite mistake,
   a renamed file dropping quietly out of the check.

2. **The capability tables are brought back in line.** All three now say
   deletion is reversible, name `grave`/`restore`, and state the 1000-row cap and
   the archived count in `stats`. This is prose, so no test enforces it -- the
   honest statement is that it needed a human to compare four tables, which is
   what happened.

3. **`AGENTS.md` is corrected** where it claimed the archive never expires.

**Why not test everything.** A test can assert that a list is complete because a
list is a fact with a shape. A capability table asserting "Partial, with these
caveats" is a translation of a design decision, and there is no mechanical way
to compare a Japanese sentence with an English one and decide they say the same
thing. Over-testing prose would produce a test that passes on any prose.

**Evidence.** The widened test is verified to fail: removing the two tool rows
from `README.zh-CN.md` reddens
`test_doc_lists_every_tool[README.zh-CN.md]` with
`omits ['b4a_grave', 'b4a_restore']`. With the rows restored, nine tests pass.

`test_every_readme_is_covered` would have failed on the state this decision
found: three files on disk, none in the list. It was written after the fix, so
that specific red was not observed -- what was observed is the tool-omission
red above, which is the primary guard.

**What this does not establish.** The translations are now structurally
complete, not verified as accurate. Nothing checks that
`README.ja.md`'s prose says the same thing as `README.md`'s, only that it names
every tool. A translation that mistranslates a capability row still passes. The
four tables were compared by hand once, in this round; they will drift again,
and only the tool list is protected.

## D-063 Deleting rows never freed a byte, and the WAL was 17x the database

**Context.** D-061 capped the graveyard at 1000 tombstones and closed with the
honest note that nothing compacted it. That note was read as a disk-space
triviality. Measured, it was not.

A store of 300 rows pruned down to 5 held **4,415,040 bytes** on disk:

```
main    245,760
-wal  4,128,272
-shm     32,768
```

The database was 245 KB. The write-ahead log was 4.1 MB, seventeen times the
data it described, because every one of the 295 deletes was still in it. And
no command in the CLI or the MCP surface touched either file: `grep -i vacuum
cli.py mcp_server.py` returned nothing.

For a store whose whole premise is that forgetting is a feature, "forgetting
costs you disk" is not a rounding error. A user pruning on a schedule watched
the file grow.

**Decision.** `store.compact()`, exposed as CLI `compact [--apply]` and MCP
`b4a_compact {apply}`. It returns before/after bytes per file and a total.

**Two statements, and neither works alone.** This is the part a reasonable
first implementation gets wrong:

- `VACUUM` alone changed the on-disk total by **zero bytes**. It rewrote the
  pages, and every byte of the result went back into the log.
- `wal_checkpoint(TRUNCATE)` alone empties the log and leaves the main file's
  free pages exactly where they were.

Together: 4,415,040 -> 401,408 bytes, **90.9% reclaimed**, with `restore`
confirmed still working on the compacted store.

**Order matters, and the wrong order was measured too.** Checkpointing first
and then vacuuming left 1,042,576 bytes, because VACUUM's own output went into
a log nothing truncated afterwards. So the sequence is VACUUM, then checkpoint.
The reverse check that skips only the checkpoint produces a *negative*
`reclaimed` -- VACUUM alone made the store larger.

**What it measures.** `disk_bytes()` returns main, wal, shm and total. A
"database size" that reads only the main file reports 245 KB where the user
pays for 4.4 MB; the split is in the return value so no report can quietly
understate it.

**Refusing inside a transaction.** SQLite raises `cannot VACUUM from within a
transaction`. The tempting workaround -- commit whatever is pending, then
compact -- would silently publish someone else's half-finished write. The
method raises `RuntimeError` instead, and the CLI exits 1 with the message.

**Dry run by default, for a different reason than deletion.** Compaction is not
destructive, but it holds a write lock and rewrites the whole file, and a model
deciding to reclaim space on a large store mid-conversation is not a thing to
do without a human saying so. Same default as `b4a_forget_decayed`, different
hazard.

**Evidence.** 13 tests in `tests/test_compact.py`. Every one measures the file
rather than a return code, because an implementation that computes the numbers
and changes nothing would pass any assertion on the payload. Three sabotages,
each a plausible wrong version, were each verified to redden tests:

- skip VACUUM -> `test_it_actually_shrinks_the_files`,
  `test_apply_reclaims_and_says_how_much`, `test_apply_true_compacts` fail;
- skip the checkpoint -> additionally `test_it_truncates_the_wal` fails and
  `reclaimed` comes back negative;
- skip both -> the same set fails.

`test_restore_still_works_after_compaction` pins the property that makes
compaction safe to offer: the archive survives it.

No retrieval number moved: hit@1 0.9500 / MRR 0.9613, LoCoMo 0.7054 / 0.7921,
PMB 42/43 and 74/77. 656 tests pass.

**What this does not establish.** Nothing schedules it. A long-running store
still grows until someone runs `compact`, and the tool is deliberately manual
because compaction blocks other writers -- doing it behind the user's back
during a conversation would trade disk for latency at the worst moment. The
right automatic trigger is a maintenance window this library does not own.

## D-064 The store suggests compaction, because the WAL was the wrong signal

**Context.** D-063 shipped `compact` and closed by admitting nothing called it.
The user proposed the obvious fix: have the tool say when compaction is worth
running, and leave the decision to the caller.

**The signal that looked right was wrong.** The first candidate was the WAL,
since D-063's headline measurement was 4.1 MB of `-wal` against a 245 KB
database. Measured on a store that had never deleted a row:

```
after 50 writes     wal =   955,872
after 200 writes    wal = 3,666,832
after 500 writes    wal = 4,132,392
after 1000 writes   wal = 4,140,632
after 2000 writes   wal = 4,140,632
```

The WAL plateaus at 4.13 MB because `wal_autocheckpoint` is 1000 pages: it is
bounded by design, and it is that size on a perfectly healthy store. A hint
keyed on WAL size would fire on every store that had ever been written to,
which is the definition of a useless warning.

**The signal that is the thing itself.** SQLite's freelist: pages the file
reserves and no row uses. Those are exactly the bytes `compact` returns.

```
never-deleted store, 600 writes      freelist 0 of 199 pages  (0.0%)
3000 rows pruned to 50               freelist 853 of 1072    (79.6%, 3.49 MB)
after compact                         freelist 0
real store, 2988 rows, never pruned   freelist 0
```

Zero false positives on the two stores that needed nothing, a clear signal on
the one that did.

**Decision.** `store.compaction_hint()` returns `None` or a dict with
`free_bytes`, `free_ratio`, `free_pages`, `page_count` and a sentence. Both
thresholds must hold: **at least 30% of pages free AND at least 256 KB of
them.**

The ratio alone fires on a tiny store that deleted a few rows. The byte floor
alone fires on a huge store with a little slack. Measured across sizes:

```
  rows  keep  free_ratio  free_bytes
   100    10       31.1%      0.05 MB
   300    30       39.7%      0.20 MB
  1000   100       42.5%      0.66 MB
  3000   300       74.1%      3.43 MB
```

A 1 MB floor was tried first and would have stayed silent on the 1000-row case
at 0.66 MB -- a store that had legitimately dropped 90% of itself. 256 KB is
the smallest floor that still ignores the 100-row case.

**It surfaces, it does not act.** `b4a_stats`, `b4a_recall` (both the found and
empty paths) and CLI `stats` include it. **Nothing calls `compact`.** This is
the same split as `corpus_missing` (D-018): the store reports a fact, the caller
decides what it means. The user asked for the suggestion specifically instead of
automatic compaction, and the reason it is the right shape is that compaction
holds a write lock and rewrites the file -- doing that mid-conversation would
trade latency for disk at the worst moment.

The hint is a separate JSON key, so a reader that only inspects `found` and
`evidence` sees byte-identical output to before. Verified by a test that
compares a query's ids and scores with the hint present and absent.

**Cost.** Three PRAGMAs, measured 227us against 2.4ms for a small search -- 9%
of a query, which is why it can run on every recall rather than only on `stats`.

**Evidence.** 15 tests in `tests/test_compaction_hint.py`. Sabotage-verified:

- threshold set unreachable -> 8 tests fail;
- byte floor set to 0 -> the small-store test fails;
- ratio set to 0 -> **nothing fails, and that is correct**: a never-deleted
  store has freelist 0, so the comparison cannot fire. A first version of this
  decision treated that as a gap and hunted for a test to catch it; the
  measurement showed the worry was misplaced, and `test_writes_alone_leave_the
  _freelist_empty` now pins the property that makes it safe.

No retrieval number moved: hit@1 0.9500 / MRR 0.9613, LoCoMo 0.7054 / 0.7921,
PMB 42/43 and 74/77.

**What this does not establish.** The thresholds are chosen, not fitted; 30% and
256 KB are where the measured cases separate, not where an optimum lives. A
store with very large records could want a different floor. And the hint reaches
an agent only if its client shows it the tool result -- a client that renders
`found` and drops unknown keys will never surface the suggestion.

## D-065 Memories record who wrote them

**Context.** One store is shared by several agents -- this machine's CodeWhale
(`SpikeBot 000(CodeWhale-LOCAL)`), OpenDesign (`SpikeBot 007(OpenDesign-LOCAL)`),
the QQ gateway and so on. A reader looking at a remembered claim could not tell
whose claim it was: the `role` column says user/assistant, not which agent was
speaking.

**Decision.** Every memory carries a `writer` column: the calling agent's own
name, filled by the caller. `b4a_remember` takes a `writer` string argument
whose schema description tells the model to default it to its own name (the
same one it signs with). When the caller omits it, the MCP server falls back to
the `BRAIN4AGENT_WRITER` environment variable -- empty by default, so nothing
changes for existing callers. The CLI gets `--writer` on `add`, `remember` and
exchange. `MemoryStore.add()` / `remember()` / `remember_exchange()` /
`add_exchange()` all take `writer: str = ""` and thread it through, so a
distilled memory and every raw turn of a failed extraction keep the same writer.

**A plain column, not a tag.** The obvious shortcut was `writer:` as a tag,
matching `date:` / `kind:` / `project:` (D-040). That fails on the first real
name: `SpikeBot 007(OpenDesign-LOCAL)` contains a space, and `add()` rejects any
tag with a space (it would corrupt the space-joined `tags` column). The writer is
its own column, surfaced in `b4a_recall` evidence rows, `b4a_session` turns and
`b4a_grave` rows.

**The graveyard mirrors it.** `_archive` writes an explicit column list and
`restore` re-inserts by name, so the `graveyard` table gains the same `writer`
column and `_migrate` adds it to both tables (`ALTER TABLE ... DEFAULT ''`).
Rows written or archived before the column existed keep an empty writer rather
than a guessed one.

**Empty is honest.** A caller that passes no writer gets `writer == ""` -- the
store records what it was told and nothing more. Existing rows stay empty after
migration; backfilling them would be inventing provenance.

**Filtering and counting by writer.** `search(writers=[...])` keeps only
memories whose `writer` exactly matches one of the names; an unnamed memory
(empty writer) never matches a named one, and omitting `writers` searches
everything as before. `b4a_recall` exposes the same parameter as `writers`;
CLI `search` and `recall-context` take repeatable `--writer`. On the count
side, `store.writer_counts()` returns live memories per writer, most prolific
first, with `""` as its own key for unnamed rows; `b4a_stats` and CLI `stats`
print a `writers:` breakdown (unnamed as `(unnamed)`), and CLI `search` prints
`writer=...` on each evidence header when the matched memory has one.

**Evidence.** 32 tests in `tests/test_writer.py`: store round-trip, default
empty, spaces accepted, stripping, not folded into tags, persistence across
reopen, both `remember` paths, `add_exchange`, graveyard/restore round-trip,
old-database migration for both tables, CLI `--writer` on all three write
commands, MCP explicit + env-default + override + recall/session reporting,
writer filter (named only, unnamed excluded, expansion respects it), writer
counts, CLI search/stats output, MCP recall filter and stats breakdown.
Sabotage-verified: writing an empty writer in `add()` turned 7 of the tests
red.

No retrieval number moved: the column is metadata only, not indexed; a
filtered search takes the same path as `tags`/`kinds` filtering and ranks the
whole matching set before truncating.

## D-066 CodeWhale can inject memory, and it is a hook rather than a tool

**Context.** Every integration shipped so far is pull-only. The MCP server waits
to be called; the skill waits to be read. That covers "the user asked about
something from before" and misses the case the store was built for: the task is
about to touch something we already have context on, and no one thought to ask.
A memory system that only answers questions is a search engine, not memory.

CodeWhale has the missing half: 16 lifecycle events, and `message_submit` is one
of three *guiding* events -- a hook may replace the submitted text before the
model sees it (`docs/HOOKS.md`). The contract is JSON in, optional JSON out:
print `{"text": "..."}` and exit 0 to replace; print nothing, or omit `text`, and
the prompt passes through untouched; exit 2 to block the submission outright.

**Decision.** A second entry point, `recall-hook`, reusing the retrieval and
shaping that `recall-context` already had. Both call one private
`_recall_block()`, so the excerpts are byte-identical and only the wire format
differs -- plain text for a shell pipe, JSON for CodeWhale. Two copies of that
logic would have drifted within a release.

**Silence is the safe answer, so every failure path returns it.** A hook that
crashes into a half-written JSON document is worse than no hook: CodeWhale would
discard the replacement, but a stack trace on stdout is not a valid payload and
the submission is at the mercy of how the client parses it. Empty stdin, invalid
JSON, a JSON array instead of an object, a missing or non-string `text`, a
missing database file -- all exit 0 with no stdout. The user's prompt is then
exactly what they typed. `tests/test_recall_hook_codewhale.py` asserts each one,
because "it worked on my machine" is not a property of an error path.

**Size bound: drop the injection, never the prompt.** CodeWhale rejects a
replacement longer than 32 000 characters -- logged and ignored. Truncating the
combined text to fit would eat the user's own words, so the hook measures first
and yields instead: no memory this turn, prompt intact. `recall-context` has the
opposite pressure (its output is the whole channel) and keeps truncating.

**Why a hook fixes the Windows encoding bug for free.** `hooks/README.md`
documents a defect this project could not fix from the inside: PowerShell 5.1
turns each CJK character into `?` while filling a pipe, before any script code
runs, so `部署目录在哪` arrives as six `3f` bytes. That path needed the caller to
set `$OutputEncoding` and was silently useless when it forgot. CodeWhale spawns
hooks with `cmd /C` and speaks JSON over the pipe, so the prompt never crosses a
console code page. The tests feed UTF-8 bytes directly and assert both that the
Chinese survives and that no U+FFFD appears. The PowerShell wrapper stays for
clients that hand a prompt to a shell; it is no longer the recommended path on
Windows.

**Evidence.** 17 tests in `tests/test_recall_hook_codewhale.py`: preamble plus
verbatim-prompt preservation, CJK round-trip, silence on nothing-relevant /
empty stdin / whitespace / non-JSON / non-object JSON / missing key / non-string
`text` / missing database, the 32 000-character bound in both directions,
`--writer` / `--tag` / `-k` filters, and that the shipped
`integrations/codewhale/hooks.toml` still names a real event and command.
Full suite 720 passed (was 703). Retrieval unchanged, as expected -- no code
on the ranking path was touched: hit@1 0.9500, hit@5 1.0000, MRR 0.9613.

**Rejected.** (a) Letting the hook exit 2 to block submissions: a memory lookup
has no business stopping a user's message. (b) Injecting on every turn with a
"nothing relevant" line: that trains the model to skip the block, and it costs
tokens forever. (c) Writing the replacement through `print()`: the console code
page would mangle it on Windows; the hook writes raw UTF-8 bytes to
`sys.stdout.buffer`.

## D-067 The CodeWhale integration ships as a plugin bundle

**Context.** The hook and the skill were both correct and both described as
"copy this into your config". That is two manual edits, one of which needs the
right TOML block pasted at the right indentation into a file the user may have
open, and the other a `cp -r` into a directory that differs per client. Every
manual step is a place where the shipped thing and the documented thing drift
apart, and the failure is silent: a hook that never fires looks like a hook with
nothing to say.

CodeWhale has a distribution format for exactly this -- a plugin bundle under
`~/.codewhale/plugins/<name>/` contributing skills, commands, hooks and MCP
servers as one reviewed unit. So `integrations/codewhale/brain4agent/` carries a
`plugin.json`, the hook, and a copy of the skill.

**Decision: package the hook and the skill, not the MCP server.** The bundle is
not a fourth integration; it is the existing two delivered together.

Three constraints came out of reading the host, not from preference:

*Hook subprocess environment.* `crates/engine/src/hooks/executor.rs` contains no
`PLUGIN_ROOT`, no `PLUGIN_DATA` and no `env_clear` -- the child gets
`.current_dir(&working_dir)` and `.envs(&env)` on top of the inherited
environment. So `BRAIN4AGENT_DB` reaches the hook, but nothing in the bundle can
know where the bundle is. The hook therefore cannot ship a database path at all.

*No `working_dir` in a plugin hook.* Plugin hooks run in the active workspace,
which is a different directory in every session, and `crates/engine/src/hooks/config.rs`
rejects a plugin hooks file that sets one. A *relative* database path would
therefore resolve against whatever workspace the session is in, giving one
database per workspace -- worse than no memory, because each one looks empty.

⚠️ **Corrected by D-068.** This entry originally went on to say that an absolute
path in an argument is rejected by plugin validation, citing
`docs/zh_hans/PLUGIN_BUNDLES.md`, and concluded that `BRAIN4AGENT_DB` from the
host environment was the only correct source. That was wrong. The "absolute
arguments and parent traversal are rejected" sentence sits in the *MCP server*
section of that document (lines 153-160, "Local stdio environment entries",
"Every stdio argument"), and it governs `mcp_servers` arguments. It was read as a
hooks rule and never tested. D-068 tested it: a hook command carrying an
absolute `--db` installs, and the hook then injects. The shipped bundle still
ships no path -- a path baked into a public bundle would be one machine's -- but
the path no longer has to come from the environment, because the installer can
write it into a per-install copy.

*No `mcp.json` in this bundle.* A plugin-contributed stdio server inherits only
CodeWhale's scrubbed base environment plus explicitly reviewed `${SOURCE_ENV}`
mappings, while a user-written MCP config keeps a wider one. A memory server
needs its database path, that path cannot be an argument, and relying on the
scrubbed environment to carry a variable with no review mapping is exactly the
kind of thing that works until it doesn't. So the MCP server stays hand-configured.

There is a second, more important reason: shipping a server in the bundle would
mean two memory servers in one client -- the plugin's and the one the user
already configured. That is D-031, measured: the agent queried nmem, reported
"not in memory", and the memory was in b4a. The hook can only inject and never
records, so the bundle and the hand-configured server complement each other
instead of competing. One store, one server, one writer.

**The skill is duplicated on purpose.** `plugin.json` can only point at paths
inside the bundle, so the skill has to exist there as well as in
`integrations/skills/brain4agent/`. Two copies drift. `TestSkillCopies` asserts
the two files are byte-identical, so a fix applied to one and not the other is a
red test rather than a stale copy shipped to half the users.

**Evidence.** `tests/test_plugin_bundle.py`, 19 tests, all passing alongside the
17 in `tests/test_recall_hook_codewhale.py` (36 passed in 19.16s). Cover: the
manifest's root keys are exactly the closed 10-key set `validate_plugin_json`
accepts, `author` is an object with a required `name` (the string form is
rejected by the host), `keywords` is a string array, the name satisfies
`is_standard_plugin_name` and equals its own directory, the version matches
`pyproject.toml`, every declared component path exists, `display_name` is not
mistaken for a path spec, and every path spec is a table rather than a bare
string.

The hook component is checked harder, because its failure mode is silence: the
hook is enabled, sets no `default_timeout_secs` (when present it *replaces* each
hook's own `timeout_secs` instead of supplying a default), never sets
`working_dir`, never backgrounds (a background hook's stdout is discarded, so it
could never transform the submission), carries `continue_on_error = true`, and
is a single line because the host runs it through `cmd /C` / `sh -c`. Its
command is asserted equal to the standalone `integrations/codewhale/hooks.toml`
one, so the two delivery paths cannot drift.

`tools/check_plugin_mutations.py` proves the tests touch what they claim. It
breaks the bundle three ways and requires each break to fail the suite: an
unknown root key (closed schema), an added hook declaring `working_dir`, and a
diverged skill copy. It restores the files in a `finally` block and re-runs to
confirm green. The second mutation first came back **not caught** -- the
assertions read `hooks[0]` only, while its extra `working_dir` landed on
`hooks[1]`. That is the exact failure AGENTS.md warns about: a green test whose
assertion does not exist. The assertions now iterate every hook, and all three
mutations are caught.

**Not verified from here.** `/plugin validate`, `/plugin enable` and
`/plugin trust` only run inside a CodeWhale session, so the bundle has been
checked against the host's validation rules as read from its source, not by
installing it. That check is the user's to run; the install steps in
`integrations/README.md` are written to be followed in order, including the fact
that a fresh bundle arrives disabled *and* untrusted, which look like one step
and are two.

**Rejected.** (a) A `plugin.toml` legacy manifest instead of `plugin.json`: the
host reads `plugin.json` first and it is the format with a published schema.
(b) Putting `--writer` into the shipped command: which agent is writing is the
user's configuration, not a library default, and a hardcoded identity would
attribute every memory to one agent across a shared database. The commented
alternative stays in the hooks file.

## D-068 The installer writes the database path into a per-install bundle

**Context.** D-067 left one manual step: `BRAIN4AGENT_DB` had to be set in the
shell that launches CodeWhale, because a plugin hook cannot set an environment
variable for itself (`struct Hook` in `crates/config/src/hooks.rs` carries
`command`, `condition`, `timeout_secs`, `background`, `continue_on_error`,
`name` -- no `env` field). A setup step that depends on remembering to export a
variable before launching a program is a step people skip once and then wonder
why memory never arrives: the hook stays silent by design, so a misconfigured
hook looks exactly like a correctly configured one with nothing to say.

**Decision: `tools/install-codewhale-plugin.ps1` copies the bundle, writes the
path into the copy's hook command, and installs that.** The shipped bundle still
carries no path -- it is public, and one machine's path does not belong in it --
but the copy does, and the copy is what gets installed.

This works because `--db` is a **global** argument on Brain4Agent's root parser
(`cli.py`, `p.add_argument("--db", ...)` before the subparsers), so
`brain4agent --db <path> recall-hook ...` parses. Had `--db` lived on a
subcommand, the generated command would have failed at runtime while `plugins
install` still reported success.

**The correction that made this possible.** D-067 asserted that plugin
validation rejects absolute paths in hook arguments, on the strength of
`docs/PLUGIN_BUNDLES.md`. That is a misreading: the sentence sits in the MCP
server section ("Local stdio environment entries", "Every stdio argument") and
governs `mcp_servers` argv. The only hook-specific rejection in
`crates/engine/src/hooks/config.rs` is `working_dir`. Tested rather than argued:
a bundle whose hook command carries `--db D:/.../b4a.db` installs, and the hook
then injects 2150 bytes for a matching prompt.

**A test that would have been vacuous.** `plugins install` does *not* parse the
hooks file -- proven by a negative control that installed a bundle whose hooks
file sets the explicitly rejected `working_dir`, and watching it succeed with
empty diagnostics. So "the absolute-path bundle installed cleanly" proves
nothing on its own, and any install-time reasoning about hook validity is
worthless. The rejection only fires when hooks load. The installer therefore
validates its own output with `tomllib` instead of trusting the exit code.

**Windows paths in TOML.** A basic (double-quoted) string cannot carry one:
`\t` in a path segment becomes a tab and other unrecognised escapes fail the
parse. Measured on a real drive-letter path: one containing a `\t` segment parses
into a string with a tab where the backslash was, and one containing a segment
TOML does not recognise as an escape raises `Unescaped '\' in a string`. The
installer emits the command inside a **literal** string (single quotes) with
forward slashes, which survives both.

**Trust is the person's.** `plugins trust` refuses an agent-issued approval --
*"The agent may approve only a plugin it installed with `codewhale install` from
a folder inside its project"* -- and `CODEWHALE_AGENT_PROJECT` is how it knows.
The installer is not `codewhale install`, so when it runs from an agent session
the install succeeds and the trust step is refused. That is the mechanism
working, not a bug: a bundle's authority should be granted by the person who
reviewed it. The script detects the mark, warns, and prints the two commands to
run by hand. It deliberately does **not** print a `--review-token`: the joined
`content.capability` form is redacted in agent output anyway, and a token that
appears in a transcript is a token an agent could have chosen.

**Tests and their mutations.** Four tests in `TestInstallerScript` read the
anchor regex and the quoting *out of the script* rather than duplicating them,
so they exercise what the script actually does. Three mutations must each turn
the suite red: a broken anchor, a reworded shipped command, and basic quotes
instead of literal ones. The third initially came back **not caught** -- the
rewrite test hardcoded the single quotes and was asserting itself. Reading the
quoting from the script fixed it, and all three mutations are now caught.

**Not verified from here.** Whether CodeWhale actually *schedules* the rewritten
hook inside a live session. Everything above was measured by running the hook
command directly and by inspecting the host's own source and CLI, not by
observing an injection in a session. The script's final step runs the hook the
way the host will (`cmd /C`, JSON on stdin) and reports the byte count, which
closes most of that gap but not the dispatch itself.

**Rejected.** (a) Making `recall-hook` read a path from a config file next to
the bundle: plugin hooks cannot discover their own bundle root (D-067), so there
is nowhere to look. (b) Adding `--db` to the `recall-hook` subparser instead of
relying on the global: two places to look for one setting, and the global one
already has to exist for every other command. (c) Writing the path into a
system-wide environment variable from the installer: it would silently
reconfigure every agent on the machine, including ones that use a different
store.

## D-069 The plugin installs from a public source, not from a checkout

**Context.** D-067 and D-068 both assumed the person installing has the
repository. They do not. "Install" in every plugin and MCP ecosystem means one
command that names *where to download from*, not a path on the local disk --
`npx -y`, `uvx`, `openclaw plugin add`. A setup step that begins "clone this
repository" is a developer instruction wearing an installer's clothes, and it
fails the only test that matters: someone with no Python project, no checkout,
and no interest in our directory layout.

**Decision: the documented install is `codewhale plugins install
github:SparkofSpike/Brain4Agent`.** The client downloads the archive, finds the
bundle root inside it, and places it under `~/.codewhale/plugins/brain4agent/`.
Nothing is cloned, built, or pip-installed first.

What the client accepts, read from `crates/plugins/src/install/mod.rs` and
tested: `github:owner/repo`, `git:github.com/owner/repo@ref`, `npm:package@1.2.3`,
`path:`, and a plain archive URL with an optional `#path=<dir>&sha256=<hex>`
fragment. The `github:` form needs exactly one `plugin.json` in the archive --
two or more is refused with "not a mono-repo", which is why the bundle sits at a
fixed path and nothing else in the tree declares a manifest.

**And the reason a one-liner was not enough on its own.** The bundle ships
`python -X utf8 -m brain4agent recall-hook`, so the user also needs the package.
Measured against the published `0.4.0`: that version predates `recall-hook`
entirely -- `git ls-tree v0.4.0` has no `integrations/codewhale/` and its
`cli.py` has no `recall-hook` -- so `pip install Brain4Agent` followed by this
plugin yields a hook that fails with `invalid choice: 'recall-hook'`. Because the
hook is silent on every failure by design, that looks exactly like a correctly
installed hook with no matching memory. **A release containing `recall-hook` is a
prerequisite for any install path, one-liner or not.**

**Rejected: `uvx` as the shipped command.** The self-contained form is attractive
-- `uvx --from git+... brain4agent` needs no Python setup at all, exactly like
`npx -y` -- and it works: it resolves, builds, and injects a real 914-byte block
against the real database. It was rejected on measurement, in the two ways a
hook that runs on every prompt is actually paid for:

| form | warm | GitHub unreachable |
|---|---|---|
| `python -m brain4agent` | 2902 ms | n/a |
| `uvx --from git+...` | 4458-5179 ms | **18847 ms** |
| `uvx --from Brain4Agent==0.4.0` | 1294-2730 ms | n/a |

18847 ms against `timeout_secs = 20` is the disqualifier: a hook that spends its
entire budget waiting on a git fetch does not inject memory, it delays every
prompt. `uvx --offline` drops it to 397 ms, but that only helps once the cache is
warm, which is not the state a new user is in.

So both forms ship, and the fast one is active. The `uvx` command stays in both
hooks files as a commented fallback with its own `timeout_secs = 120`, because
the users it serves -- no package installed -- are real, they just are not the
common case. `test_the_self_contained_form_stays_documentable` and
`test_the_active_form_needs_no_fetch` keep the fallback pinned and the active
command offline; four mutations (unpinned source, missing timeout, deleted
fallback, uvx promoted to active) each turn the suite red.

**The pin is a tag now.** `v0.4.0` predates the bundle, so during development the
documented pin was the commit `2dc3791`. After the 0.5.0 release every documented
pin names `v0.5.0` instead: a tag is what a reader can check against the
changelog, and `git ls-tree v0.5.0` proves it contains the bundle.

The `uvx` fallback pins the PyPI version rather than the git tag, for a measured
reason. `uvx --from Brain4Agent==0.5.0` resolves a wheel from uv's cache and
measured 2352 ms; `uvx --from git+...@v0.5.0` measured 20107 ms on a cold cache,
because it clones and builds from source. 20107 ms against a 20 s hook timeout is
not a slow hook, it is a broken one. The tag is still the right pin for
`plugins install`, which downloads once at install time rather than on every
prompt.

**Still true from D-068.** Trust is the person's: `plugins trust` refuses an
agent-issued approval, so an install run from an agent session stops at that step
by design. The database path is still not in the shipped bundle; a one-liner
installs the hook, and the path comes from `BRAIN4AGENT_DB` or from
`tools/install-codewhale-plugin.ps1` for anyone who does have a checkout.

## D-070 The default database is per-user, not per-working-directory

**Context.** `default_db()` returned `./brain.db`, and its docstring defended
that: "a memory database that quietly writes to the home directory is hard to
find and easy to lose". The reasoning is sound for a script a person runs by hand
from their project. It is wrong for every way this project is actually used.

Two facts, both discovered by testing rather than reasoning:

* An MCP server is spawned by a client that gives no promise about its working
directory. The protocol passes none.
* A CodeWhale plugin hook runs in the *active workspace*, and a plugin hook may
  not set `working_dir` -- `crates/engine/src/hooks/config.rs` rejects it by
  name. So the hook inherited whatever project happened to be open.

Together those made one database per directory. The failure is silent in the
worst way: `recall-hook` exits 0 and prints nothing when nothing matches, so a
hook reading the wrong file is indistinguishable from a hook correctly finding
nothing. Real use confirms the intent: the author's store holds 3,000+ sessions
from many projects, which is what makes cross-project recall work at all.

**Decision: the fallback is the platform's per-user data directory, and it is
absolute.** Precedence is unchanged -- `--db`, then `BRAIN4AGENT_DB`, then this:

| platform | path |
|---|---|
| Windows | `%LOCALAPPDATA%\brain4agent\brain.db` |
| macOS | `~/Library/Application Support/brain4agent/brain.db` |
| Linux | `$XDG_DATA_HOME/brain4agent/brain.db`, else `~/.local/share/...` |

`LOCALAPPDATA` rather than `APPDATA` on Windows: a roaming profile copies the
directory between machines, and a SQLite file with a live `-wal` sibling does not
survive that copy reliably. Three `sys.platform` branches and `os.environ`, no
`platformdirs` -- the core keeps `dependencies = []` (D-004). `MemoryStore`
already creates parents (`Path.mkdir(parents=True, exist_ok=True)`), so a first
run needs no init step; verified against a non-existent nested path.

**One definition, in `brain4agent.paths`.** `cli.py` and `mcp_server.py` each
carried a copy. Two copies of a default is precisely how a CLI writes to one file
while the server reads another -- the shape of D-031 and D-034, where the answer
was a confident "not in memory" about something that was in memory.
`MemoryStore`'s own `"brain.db"` parameter default stays: a library may not guess
where a caller's data belongs, and every test passes a path explicitly.

**Migration is a command, not a side effect.** `relocate-db` copies, dry-run by
default. Silently moving a file on someone else's disk is not a decision a default
may make, and a wrong guess costs them the memories they came for. It refuses to
overwrite a target that already holds memories without `--force`, which keeps the
replaced file as `.replaced`.

The copy goes through SQLite's `backup()` API rather than `shutil.copy2`, because
in WAL mode a commit lands in the `-wal` sibling before any checkpoint: copying
the main file alone can produce a database missing its newest writes with no
error. Measured while writing the test -- 4 commits, `-wal` present during the
write, and a plain file copy yields 0 visible rows in that window. The source is
never modified or deleted; verified by counting rows on both sides (3,150 rows
copied from a copy of the real store, source unchanged).

**Tests, and what proved them.** 19 tests in `tests/test_paths.py` cover each
platform branch, that the default is absolute, that it does not move when the
working directory changes, and every `relocate-db` path. Five mutations each turn
the suite red: relative fallback restored, Windows preferring `APPDATA`, a second
default grown back in `mcp_server.py`, a plain file copy instead of the backup
API, and overwriting a populated target.

One mutation initially produced "1 error" rather than a test failure -- the
mutated module failed to import, so nothing was actually asserted. Re-run with a
syntactically valid plain-copy mutation, the WAL test failed by name. The first
result looked like a catch and was not one.

**Rejected.** (a) `~/brain4agent/brain.db` on every platform: simpler, but it puts
application data in a home directory on Windows and ignores the macOS convention.
(b) Searching upward for a `.brain4agent/` directory, the way `git` finds a repo:
that restores the per-project split that caused the bug, and a hook still cannot
choose which project it is in. (c) Auto-migrating on first run: convenient, and
exactly the kind of guess that silently adopts a stranger's database if the
working directory happens to contain one.

## D-071 Marketplace submission waits on the update question (open work)

**Decision: not submitted yet.** The plugin works and the install path is
public, but a catalog entry would be a promise this project cannot currently
keep, and the reason is in the host's own code rather than in taste.

`crates/plugins/src/install/mod.rs:1024` reads `marker.spec` from the installed
bundle's `.installed-from` file and re-fetches *that* spec. `docs/PLUGIN_MARKETPLACE.md`
says the same: *"`/plugin update` re-reads the installed bundle's recorded source,
including its pin. It does not select a new source from a refreshed catalog."*

So a catalog entry pointing at one immutable archive is install-once. Measured:
install is version-pinned, `.installed-from` records that pin, and a later
`plugins update` returns `"action": "already_current"` having re-parsed the same
spec. A user reaches a new release only by uninstalling and reinstalling from a
refreshed catalog, because the name is already taken and the bytes changed so
trust must be re-reviewed.

Of the 31 entries in upstream `marketplace.json`, 13 use `path:` (code vendored
into that repository, so a refresh ships new bytes) and 18 use a remote URL, all
18 with `sha256`. The shape that keeps a reviewed entry honest is also the shape
that cannot carry an update. An externally maintained plugin therefore has to
pick between stranding users on a pinned version and naming a moving source that
lets reviewed bytes diverge from executed ones.

**Raised upstream rather than worked around:**
<https://github.com/codewhale-hq/codewhale-plugin-marketplace/issues/18> asks
whether the freeze is intended, and proposes that `update` may adopt a catalog pin
that names a *higher* version while still staging the new bytes for review. Until
that is answered, submitting a pinned entry would hand users a plugin that looks
maintained and silently is not.

**Revisit when** one of these holds: the issue is answered and says the freeze is
intended (then submit a pinned entry and document the reinstall step), an upstream
change lets `update` follow a catalog, or the plugin grows a release archive whose
URL carries the version in its path (`releases/download/vX/...`) so that a catalog
refresh and an upstream release are the same event.

**Meanwhile the public install path is `github:SparkofSpike/Brain4Agent`**, which
tracks `main` and does update in place. That is the path the docs lead with, and
it is why this decision costs users nothing today.

## D-072 Presence answers proximity before the scan, and frequencies answer the corpus summary

**Decision: two exact shortcuts in the query path; no score moved.** On the
LoCoMo run (1540 queries, 272 sessions) the query phase went from **45.4 s to
21.7 s** (29.5 to 14.1 ms/query, -52%) with every gate unchanged: zh hit@1
0.9500 / MRR 0.9613, PMB 74/77 pass and 42/43 active, LoCoMo hit@1 0.7054 /
hit@5 0.9086 / hit@10 0.9549 / MRR 0.7921. No parameter, threshold, public
function or result shape changed. A 3000-row synthetic store (1500 sessions,
200 queries of 2-5 sampled words) went from 9.30 to 8.41 ms/query.

**Where the time went.** Timers wrapped around the store's own functions on the
full LoCoMo run put two items at the top: `BM25._apply_proximity`, 23.6 s of
the 45.4 s inside `BM25.search`, and `build_evidence`, 17.4 s. Both run over the
whole store on every query for reasons the output cannot show:
`MemoryStore.search` ranks all 272 sessions before the tag filter truncates
(the open note under D-042), and `build_evidence` summarised the corpus three
times over for three fields of one result.

### `_apply_proximity`: presence decides two outcomes of three

`window_proximity` returns `best / len(want)`: the largest number of distinct
query terms sharing one window, over the number of distinct terms. So

- **no query term in the document** -> `best = 0` -> proximity 0.0, score
  unchanged. Such a document is a candidate only through a phrase pair or a
  fuzzy expansion, neither of which may take part in proximity (D-042).
- **exactly one query term in the document** -> `best = 1` -> proximity
  `1 / n`, wherever that term sits, because a term is always inside its own
  window.
- two or more -> only then does the position of each occurrence matter.

The document's term multiset, `_docs[idx]`, is what `_apply_proximity` was
already scoring against, and it is maintained next to `_seqs[idx]` in
`index_tokens`, `add_document` and `set_document`. Membership is one hash
lookup per term, and the loop stops at the second hit. The zero case appends
`score` itself, the one case computes `score * (1.0 + alpha * (1.0 / n))` --
the same float `window_proximity` returned for `best = 1` -- and
`window_proximity` is called for the rest only.

Measured on the first 120 LoCoMo queries with `window_proximity` instrumented:
13,035 calls, of which **5,511 (42%) had no query term present in the document
and 4,849 (37%) had exactly one**; 2,675 (21%) had two or more. Replaying 4,000
recorded call shapes with a timer per class, the zero class held 44.9% of the
scan time and the one class 35.2% -- **80.1% skipped**. Over the full run
`_apply_proximity` fell from 23.56 s to 7.11 s.

### `build_evidence`: frequencies first, join never on the undated path

`build_evidence` joined every session into one string on every query
(`"\n".join(whole)`) to test `t not in joined` for `corpus_missing`, counted
`sum(1 for x in texts if t in x)` per term for `term_frequencies`, and then
walked every session per term once more for `corpus_terms = sum(1 for t in
q_terms if any(t in x for x in texts))`. A question term comes from a word
tokeniser and holds no newline, so on the undated path `t in joined` is true
exactly when some session holds `t` -- which is what the frequency count has
just measured. `corpus_missing` becomes `[t for t in q_terms if not
term_frequencies[t]]` and `corpus_terms` `sum(1 for t in q_terms if
term_frequencies[t])`; the join and the second walk are gone. On LoCoMo
`build_evidence` fell from 17.44 s to 10.66 s; on the synthetic store from 5.0
to 4.4 ms/query.

The dated path (`as_of`, `known_as_of`) keeps both old operations, because there
`corpus_texts` is the full store while `texts` is the era: frequency and
`corpus_terms` stay inside the era, `corpus_missing` stays about the store, and
the two inputs genuinely differ (D-047). The join costs 0.18 ms/query on the
synthetic store.

### Why this is exact

- **Differential check, old code against new**, 400 randomised BM25
  configurations: document lengths 5-900 tokens, bonuses 0.5-3.0, windows 1-40,
  term floors 0-5, length floors 0-150, phrase bonuses 0-0.3, ASCII and
  non-ASCII queries, `top_k` 1/2/5/all -- **0 mismatches**, compared as the
  returned `(id, score)` lists. (D-076 re-ran a narrower 300-configuration
  subset against a later tree: 7,200 results, 0 mismatches. The two counts
  measure different harnesses, not two readings of one.)
- **5,040 `MemoryStore.search` calls** over randomised stores (1-9 sessions,
  dated and undated writes, tags, supersede, forget) across plain reads,
  `tags`, `as_of`, `known_as_of`, `include_superseded`, `weight_blend` and
  `expand_refs` -- **0 mismatches** in every field of `SearchResult` and
  `Evidence`, `term_frequencies`, `corpus_missing` and `corpus_terms` included.
- Both LoCoMo and the other gates reproduce the baseline to four decimals.

The differential harnesses were scratch scripts and are not committed, as with
D-042's probes; the tests below are the part that stays.

### Tests

- `tests/test_proximity.py::test_window_scan_is_skipped_unless_two_terms_are_present`
  counts calls into `window_proximity` for documents holding none, one, two and
  five distinct query terms, and asserts two calls. **It fails on the old code
  with four.**
- `test_presence_shortcut_agrees_with_the_window_arithmetic` compares every
  score with `score * (1 + alpha * window_proximity(...))` and asserts that the
  three branches are the ones exercised (unchanged, `1 + alpha / n`, scanned).
- `test_empty_query_terms_leave_scores_unchanged` covers the degenerate input
  the shortcut at first broke: with `proximity_min_terms=0` a query with no
  ASCII term passes an empty `q_distinct` to the re-rank, where `1.0 /
  len(q_distinct)` raised `ZeroDivisionError` instead of keeping every score as
  `window_proximity([], ...)` returning 0.0 had done.
- `tests/test_evidence.py::TestCorpusSummary` pins `corpus_missing` and
  `corpus_terms` to the frequency dict on an undated read, and pins the split
  between era and store on a dated read: a term that exists only after `as_of`
  has frequency 0 and is not in `corpus_missing`.

### Rejected

- **Rewriting `window_proximity`.** A slot-indexed sliding window and a
  two-pass positions-then-terms variant were written and checked equal to the
  current function on 1,500 recorded calls; replayed over 4,000 calls they took
  0.483 s (worse) and 0.329 s, against 0.328 s for the current function. The
  scan is already linear in occurrences; the win is in not calling it.
- **`map(contains, texts, repeat(t))` for the frequency count:** 8.67 s against
  8.68 s for the generator over the full LoCoMo corpus -- noise, not a change.
- **Dropping the dated join too:** that would make `corpus_missing` describe the
  era and contradict what D-047 promises the field means.

**Caveats.**

- The shortcut assumes `_docs[idx]` and `_seqs[idx]` describe the same
  document. They are written together today; a future path that edits one
  without the other would make the presence check disagree with the tokens the
  scan sees. That is the same invariant `_lens[idx] >= floor` already relies on.
- The *dated* path still tests `t not in "\n".join(corpus_texts)`, so it relies
  on no question term containing a line separator -- otherwise the term would
  match the join itself and be reported as present forever. `question_terms`
  cannot produce one today (both tokenisers split on every separator), and
  `test_question_terms_never_contain_a_line_separator` pins it. The undated path
  no longer joins at all: it reads `corpus_missing` off `term_frequencies`, which
  is a comparison and not a substring test, so it is correct for any term.
- The synthetic store moves only 10% because its rows sit far below the
  three-window floor: the proximity saving belongs to long-session corpora like
  LoCoMo, the evidence saving to every store.
- Still open, unchanged: pushing the tag filter into the ranker (about 90% of
  LoCoMo's proximity work lands on sessions the query excluded; D-042), and the
  `_fold_sessions` cost. Neither is touched here.

## D-073 A disabled proximity window keeps every score

**Decision: the single-term presence shortcut only applies when the window is
usable.** `window_proximity` opens with `if not want or window < 1: return 0.0`,
before it reads a token. The first presence shortcut (D-072) computed
`single = 1.0 / len(q_distinct)` unconditionally, and its one-present-term
branch multiplied by `1 + alpha * single` without asking whether the window was
on. With `proximity_window` at 0 or below, the floor falls back to
`window * 3` (also non-positive), so every document clears it, and a document
holding exactly one distinct query term was boosted where the old code returned
its score unchanged. Documents holding zero terms, or two or more through
`window_proximity`, were unaffected.

The shortcut is now gated on `self.proximity_window >= 1`. The default is 40,
so every benchmark number and ordinary read is unchanged; only a caller who
switched the bonus's window off could see the difference. In a two-document
fixture (`alpha`, and `alpha beta`, 130 filler tokens, `proximity_bonus=1.0`,
`proximity_min_terms=0`, `proximity_min_doc_tokens=1`, `proximity_window=0`)
the one-term document scored 0.2739510727679112 on D-072's code and
0.1826340485119408 on the baseline and after this fix.

`tests/test_proximity.py::test_presence_shortcut_keeps_scores_when_the_window_is_disabled`
pins windows 0 and -1 against `score * (1 + alpha * window_proximity(...))`
for the zero-, one- and two-plus-term branches.

## D-074 Visibility is decided before BM25 scores and before the proximity scan

**Decision: `BM25.search` takes an optional candidate predicate, and
`MemoryStore.search` hands it the same visibility rules the post-filter used.**
A filtering read ranked the whole index (`top_k=len(index)`), then threw most of
it away: on LoCoMo's tag-filtered reads about nine of ten sessions belong to
another sample, yet each paid for a score and a `window_proximity` scan first.
That was the open note in D-042 and D-072.

`BM25.search(query, top_k=10, candidate_filter=None)` now asks the predicate
with a document's id for every candidate that holds at least one query term,
before scoring. A False answer drops the document from the candidate set, so it
pays neither the BM25 term loop nor the proximity scan. Documents holding no
query term were never candidates and are not asked about. `top_k` applies after
the filter, and the store still passes `len(self._index)` as before.

The store builds `visible_target(mid)`: the now-familiar target choice (a dated
read keeps the row it matched; an undated read follows `superseded_by` unless
`include_superseded`) followed by the same `_visible` call on tags, kinds,
writers and windows. Its answer is cached in a per-query `resolved` dict, so a
kept row is resolved once rather than once in the predicate and again in the
loop. `seen` stays in the loop: two memories may redirect to one replacement,
and only the first in ranked order may keep the score.

**Why this is exact.** Each document's BM25 score and proximity factor depend
only on that document and the query, not on which other documents are in the
candidate set. Restricting the set before ranking therefore keeps every kept
document's float and relative order (the sort key is `(-score, insertion
order)`), and the predicate holds exactly when the post-loop would have
appended the hit. `_fold_sessions`, weight blending and ref expansion see the
same accepted list in the same order.

Measured on the same LoCoMo workload: in the staged run before the frequency
memo of D-075, `_apply_proximity` fell 11.14 s -> 3.47 s, `BM25.search`
14.35 s -> 6.11 s, and the query phase 30.82 s -> 22.35 s. Across the complete
back-to-back comparison the number of `window_proximity` calls went from
72,369 (D-072's code) to 21,202 (this work) -- about 71% fewer scans.

`tests/test_proximity.py::test_candidate_filter_skips_the_scan_without_moving_kept_scores`
checks kept results equal the unfiltered list minus one id, and that the spy is
called only for the kept long document. `test_tag_filter_reaches_the_candidate_predicate`
checks a tag-scoped store search scans one of two identical sessions and an
unscoped search scans both.

## D-075 Term frequencies are memoised against the store view they describe

**Decision: `MemoryStore` owns a term -> session-count memo for its undated
session texts; `build_evidence` reads and fills it.**

After D-072 and D-074, `build_evidence` was the largest remaining item: 11.92 s
of 25.76 s on LoCoMo. The cost was `sum(1 for x in texts if t in x)` for every
question term over all 272 session texts. Over the 1540 queries there are
14,863 term occurrences but only 1,964 distinct terms: **86.8% of occurrences
ask for a count an earlier query already computed**. Direct timing of the first
200 queries put the scan at 5.3-6.25 ms/query.

`build_evidence(..., term_df_cache=None)` uses a supplied cache only on the
undated path (`corpus_texts is None`). On a hit it takes the stored count; on a
miss it scans the texts and stores the result. A count is a pure function of
the lowercased per-session text view, so a hit is exact. The dated path passes
no cache and keeps computing from its era view, leaving the era-vs-store split
of D-047 untouched. The cap is `TERM_DF_CACHE_MAX = 4096` entries: when the
memo is full it is cleared and refilled by the next query's terms, which bounds
a long-lived server's memory while keeping LoCoMo's 1,964 distinct terms.

**Invalidation.** `_session_text` has two writers, `_reload` and `add`, and both
clear `_term_df`. Every path that deletes, prunes, restores or refreshes goes
through `_reload`; a write from another connection is caught by
`_ensure_fresh` (`PRAGMA data_version`) and reloads; `supersede` changes a
row's tokens and tags, not its text, so the memo stays valid. The memo is keyed
by term only, never by `(term, query)`.

Measured on LoCoMo: `build_evidence` 11.92 s -> 3.67 s (-69%), and together
with D-074 the query phase 25.76 s -> 9.80 s (16.72 -> 6.37 ms/query). The
synthetic 3000-row store's `build_evidence` fell 1.32 s -> 0.92 s over 200
queries; its total (9.78-10.11 ms/query across two runs, against 9.62-12.84
for the earlier versions) is not distinguishable from run-to-run noise: its
rows mostly sit below the proximity floor and its random queries repeat few
terms, so most of the memo is misses.

`tests/test_evidence.py::TestTermFrequencyMemo` covers reuse and a local append,
`forget_session` and a sibling connection's write, the dated read not taking or
touching the undated memo, and the cap emptying the dict.

## D-076 Query-term positions are cached after a document's first proximity scan

**Decision: `BM25` keeps a lazy, bounded per-document term -> positions table;
the second proximity scan of a document builds it and later scans read it.**

After D-074 and D-075, `window_proximity` was still 2.63 s of the 9.80 s LoCoMo
query phase: 21,202 calls, each walking every token of a session to collect the
positions of the query's terms. Those 272 sessions are each scanned about 78
times over the run, so the same position lists were rebuilt for every query.
D-072 rejected rewriting the scan itself, because over recorded calls the
token walk was already linear and cheap per call; it did not price the cross-
query repetition.

`BM25._pos_scanned` is a byte per document. A document's **first** proximity
scan runs the existing `window_proximity` over its tokens and sets the byte; it
allocates no table, so a one-off scan pays nothing new. On the **second** scan
`_positions_of(idx)` builds `term -> sorted token positions` once, and
`_window_proximity_from_positions` answers from those lists: take the sorted
occurrences of the query's terms, slide the same `window` over them, and
return the best distinct count over the number of distinct terms. It returns
1.0 as soon as all terms share a window -- `n / n` is exactly 1.0 and no later
window can beat it -- and returns 0.0 for an empty term list or `window < 1`,
matching `window_proximity`. Terms are de-duplicated the same way, so the two
functions agree bit for bit.

### Bounds and invalidation

- Only documents scanned at least twice allocate a table. A corpus whose
  queries each touch a document once keeps the old path and old memory use;
  a long-lived server does not accumulate one table per document ever matched.
- `POSITION_CACHE_MAX_TOKENS = 500_000` caps the summed sequence length of
  cached documents. LoCoMo's 272 sessions total 327,428 tokens, so the whole
  benchmark fits. A document that would push the total over the budget empties
  the table first (entries are rebuilt lazily on later scans); a single
  document larger than the budget is never cached.
- `index_tokens` empties `_pos`, resets `_pos_tokens`, and starts a fresh
  `_pos_scanned` of length `_n`. `add_document` appends a 0 byte and leaves
  existing tables alone, because existing documents' positions do not move.
  `set_document` empties the table and resets that document's byte to 0, so
  its next scan uses the token walk and the one after rebuilds the table.
- A disabled window returns from `_apply_proximity` before any presence work
  or position bookkeeping: every factor is 1.0, so only the ordering is left.

### Evidence

- Same-process A/B on the full LoCoMo tagged workload: 9.27 s -> 5.29 s
  (6.02 -> 3.43 ms/query) with zero whole-result differences, and all 272
  tables built in 0.12 s. That prototype built on the first scan; the committed
  form defers to the second.
- Complete staged run after D-073..D-076: **7.39 s for 1540 queries
  (4.80 ms/query)**. `bm25.search` 2.63 s, of which `_apply_proximity` 0.82 s;
  `window_proximity` is 0.03 s over 272 calls (the first scan of each session).
  `build_evidence` is 3.52 s and `_annotate` (the access-counter write) 1.05 s.
  In the same batch before this change: baseline `d70411b` 46.20 s,
  `d298374` 25.76 s, and `d298374` + D-074/D-075 9.80 s. Runs were minutes
  apart, so absolute seconds carry some machine noise; the ordering and the
  call counts do not.
- Synthetic 3000-row store: 9.36 ms/query after this change (9.78-10.11 for
  the previous step); its rows mostly sit below the proximity floor, so the
  position cache is not what moves that benchmark.

`tests/test_proximity.py` adds four tests:
`test_position_table_proximity_agrees_with_the_token_scan` (200 random token
sequences and windows -1..40 against `window_proximity`),
`test_position_cache_is_built_on_the_second_scan`,
`test_position_cache_follows_set_document_and_add_document` (including a
fresh index as the reference), and `test_position_cache_stays_within_its_token_budget`
(a three-document store under a 300-token budget, and documents larger than a
50-token budget never cached). The two existing call-counting filter tests now
spy on both the token walk and the position-table function.

The same differential harnesses are still byte-identical after this change:
300 randomised BM25 configurations (7,200 search results, windows -1, 0, 1,
5, 40, with adds and replacements) and 80 random stores (3,680 searches across
the filter and date flags, with adds, supersedes, forgets and a sibling
connection's write) against `d70411b` and `d298374`.

## D-077 Claude Code gets a hook; Codex does not, because Codex has none

**Decision: support both clients, with two different shapes, and say which is
which.** The MCP server needed no work for either -- it is a standard stdio
server over the standard protocol, and both clients load it. What was missing
was the other half: proactive recall, which is a client-side capability and
therefore differs per client.

| | MCP | skill | hook |
|---|---|---|---|
| CodeWhale | yes | yes | yes, `message_submit` |
| Claude Code | yes | yes | yes, `UserPromptSubmit` |
| Codex | yes | yes | **no event exists** |

### Claude Code: a second hook contract, not a second hook

`recall-hook` already spoke CodeWhale's contract. Claude Code's differs in three
ways that matter, and only one of them is about field names:

| | CodeWhale `message_submit` | Claude Code `UserPromptSubmit` |
|---|---|---|
| stdin field | `text` | `prompt` |
| stdout | `{"text": ...}` | plain text, appended as context |
| replaces the prompt | yes | **no** |
| exit 2 | ignored | **blocks the prompt** |
| timeout | 20 s (the CodeWhale hook sets it) | 30 s default |

The stdout row is why the CodeWhale form cannot simply be reused: Claude Code has
no replacement mechanism, so a JSON envelope would be appended verbatim as a JSON
literal -- context that is pure noise. The exit-code row is the one that can hurt
a user. Claude Code reserves exit 2 for "reject this prompt", so a hook that
crashes that way destroys their message. `recall-hook` therefore returns 0 on
every path -- unreadable bytes, a payload that is not an object, the wrong field,
a missing database -- and declines by printing nothing.

`--format claude-code` switches the input field and the output shape. The default
stays `codewhale`, so no existing installation changes behaviour, and
`test_default_format_is_still_codewhale` pins that.

**The prompt is not echoed back.** The CodeWhale form must echo, because it
replaces the submission. Here the client already has the prompt, so echoing it
would double its token cost for no gain. `test_prompt_is_not_echoed_back` is the
test for that, and it fails on a copy-paste of the CodeWhale tail.

**Truncation instead of dropping.** The CodeWhale path drops an over-long block
because there is a 32 000-character cap on the whole replacement and a truncated
prompt would be worse than no memory. Claude Code caps nothing, so there is only
the block to consider: it is cut at `CLAUDE_CODE_MAX_CONTEXT` (8 000) and marked
with an ellipsis. A fixed ceiling rather than a ratio because a hook runs on every
turn and a block that grows with the conversation is a cost that compounds.

### Codex: no hook, and no pretending otherwise

Codex exposes no event that can extend a prompt before the model reads it.
`config.toml` has a `notify` key, but it is a turn-*ended* callback -- the program
is told afterwards and cannot influence the prompt. Checked against
`codex-cli 0.160.0`: `codex --help`, `codex features`, `codex debug --help` and
`config.toml` offer nothing else.

So Codex gets MCP and the skill, and `integrations/codex/README.md` says
"there is no hook" instead of leaving the reader to discover it. A capability
matrix that shows a checkmark for every client is a matrix nobody can use.

### Why the adapter lives in the CLI and not in a shim

A shell script per client would mean the retrieval and shaping logic had two
entry points that can drift. `_recall_block` is already shared by
`recall-context` and `recall-hook`; `--format` keeps the third contract on the
same function. The only per-client code is `_hook_prompt` (which field) and the
output tail (which shape) -- about twenty lines.

### Evidence

- `tests/test_recall_hook_claude_code.py`, 17 tests. Mutation-checked: disabling
  the `--format claude-code` branch turns three of them red
  (`test_block_is_plain_text_not_json`, `test_prompt_is_not_echoed_back`,
  `test_oversized_block_is_truncated_not_dropped`), so they assert behaviour and
  not the presence of a branch.
- `tests/test_recall_hook_codewhale.py` still passes unchanged, 17 tests: the
  default path did not move.
- End-to-end against the real store with a CJK prompt: exit 0, the block comes
  back with real sessions at coverage 0.49-0.51, no `U+FFFD`. Piped through a
  file rather than a shell string, because PowerShell 5.1 mangles CJK on the way
  into a pipe -- the trap `integrations/hooks/README.md` documents.
- Both shipped config samples are parsed by a test-side check, not eyeballed:
  `hooks.json` through `json.load` (and asserted to have no keys beyond `hooks`,
  since Claude Code may reject unknown ones), the TOML through `tomllib`.

### Rejected

- **Emitting the JSON envelope for both clients.** Simpler to write, and wrong:
  Claude Code would append the literal.
- **Making Claude Code the default format.** The existing contract is CodeWhale's
  and installations in the wild use it; a version bump should not silently
  change what an unconfigured hook does.
- **Shipping a Claude Code plugin bundle in the same change.** Claude Code does
  support `hooks/hooks.json` in a plugin, and the CodeWhale bundle is a working
  template. Deferred, not rejected -- it is additive and does not change the
  contract above (D-078 records it as open work).

## D-078 A Claude Code plugin bundle is open work (open)

**Status: not built.** D-077 ships the hook as a settings snippet the user
merges by hand. A plugin bundle would replace that with one installable unit.

Claude Code reads `hooks/hooks.json` from an enabled plugin and merges it with
the user's own hooks, which is the same arrangement `integrations/codewhale/`
already uses -- `plugin.json` plus a hooks file plus a skill copy. The pieces
exist and the format is documented; what is missing is the bundle and its
verification.

Why it is deferred rather than dropped:

- **It is additive.** The hook contract does not change, so the snippet keeps
  working either way. Nothing here blocks a release.
- **The trust question differs.** CodeWhale's installer refuses an agent-issued
  `plugins trust` and leaves the approval to the person. Whether Claude Code has
  an equivalent gate, and what a bundle would need to clear it, has not been
  checked. Shipping a plugin on an unverified trust story is the mistake worth
  avoiding.
- **The distribution question is open.** CodeWhale's bundle installs from
  `github:SparkofSpike/Brain4Agent` because the repository holds exactly one
  `plugin.json`; a second bundle would make that ambiguous, and the archive
  could then be refused as a mono-repo. Where a second bundle lives is a real
  design question, not a packaging detail.

Noting it here so the next person does not re-derive it from the CodeWhale
bundle and assume the Claude Code path was simply forgotten.

## D-079 Three marketplaces, three different refusals -- none is "just submit it"

**Decision: do not submit to any official directory; ship a self-hosted
marketplace instead.** The gap is not one problem with three spellings. Each
host refuses or freezes for a different reason, and two of the three refusals are
structural rather than political.

Surveyed 2026-12-30 against `claude-code 2.1.207`, `codex-cli 0.160.0`, and the
upstream CodeWhale tree.

| host | official directory takes outside plugins? | updates reach users? | what blocks us |
|---|---|---|---|
| CodeWhale | yes, via `marketplace.json` entry | **no** -- pinned entry is frozen | the host re-fetches the recorded spec (D-071) |
| Claude Code | yes, via the directory portal | yes, merges to a tracked branch | **hooks and local MCP servers are refused for unverified orgs** |
| Codex | **no submission path found** | n/a | official catalog is OpenAI-vendored only |
| DSH | **yes -- an index you publish, no reviewer** (0.4.0-rc.2; D-080) | via npm version, or a pinned commit | the artifact must be a DSH bundle |

### Claude Code: the refusal names our two core features

`claude.com/docs/directory/publish`:

> If your organization isn't **Verified**, the directory refuses a plugin that
> includes certain components, such as a hook or a local MCP server.

Both are the product. The proactive-recall half is a `UserPromptSubmit` hook
(D-077); the pull half is a local stdio MCP server. A submission that stripped
them would be a skill folder that shells out to a CLI — which is a real thing we
ship, and not the thing worth listing.

The other gates, for the record: a paid claude.ai plan is required (Pro, Max,
Ultra, Team or Enterprise); on Team and Enterprise the submitter needs Owner or
a Directory-scoped role; the first organization to submit a given repository
folder holds that listing permanently, and the portal refuses a second
organization's attempt. Verified status is requested through **Help and appeals**
in the portal, needs a paid plan and a proven domain, and a person at Anthropic
decides. There is no application form for it.

Worth stating plainly because it is the opposite of D-071: **the directory's
update model is healthy.** "Updates without resubmitting" -- merging to the
tracked branch is the release, and the directory picks up each commit, scans it,
and serves it. The freeze that makes a CodeWhale catalog entry a trap does not
exist here. If the component restriction ever lifts, this is the door to knock
on.

### Codex: there is nothing to submit to

`codex plugin` exposes `add`, `list`, `marketplace {add,list,upgrade,remove}` and
`remove`. Every one of those operates on marketplaces the user configures. The
bundled official catalog (`openai-api-curated`, "Codex official") declares each
entry with `"source": {"source": "local", "path": "./plugins/<name>"}` -- the
plugins are vendored inside OpenAI's own runtime, and the entries that are third
party by name (circleci, sentry, superpowers, game-studio) are still local paths
in that tree. Searching for a submission portal turned up nothing.

So on Codex the only reachable catalog is one you host. That is not a downgrade
relative to CodeWhale -- `codex plugin marketplace add owner/repo` works, and
`codex plugin marketplace upgrade` refreshes the snapshot -- but it does mean the
word "marketplace" covers a user-added source, not a public store.

### DSH: no marketplace in 0.2 -- superseded by D-080

**Status: this section described 0.2.0-rc.2 and is kept for the reasoning, not
the conclusion.** Upgrading to 0.4.0-rc.2 turned up `dsh-plugin-market` and
`dsh-plugin-market-index`, which D-080 covers. What still holds below is the
publishing mechanic: it is npm, and the artifact must be a bundle.

### DSH 0.2: there is no marketplace to survey, and that changes the answer

`@deepseek-ai/dsh-plugin-manager` (0.2.0-rc.2) installs *npm packages* into a
profile. Its README is explicit about the pipeline: `inspect(spec)` resolves a
spec through `pnpm view` against the configured registry, `installBundle` runs
`pnpm add --registry`, and registries are tried in turn -- `options.registry`,
then pnpm's own, then `fallbackRegistries`, defaulting to
`https://registry.npmmirror.com/`. The word `marketplace` appears zero times in
the compiled module.

So the question "can we submit to DSH's marketplace" has no referent. DSH has a
package registry and a bundle format (`package.json` with a `dsh` key:
`manifestVersion`, `bundle.patch` pointing at a `cordis.patch.yml`), and
publishing is `npm publish`. Two consequences that matter:

- **Distribution is easier than the other three**, not harder: a published npm
  package is reachable by `dsh plugin <profile> install <name>`, and version
  updates ride the registry like any dependency. No reviewer, no catalog entry.
- **But the artifact must be a DSH bundle**, which is a Cordis plugin package --
  TypeScript, in-process, carrying a `cordis.patch.yml`. Brain4Agent is a Python
  library with a stdio MCP server. There is no version of "publish Brain4Agent to
  npm" that produces a DSH bundle, because the bundle *is* host code that runs in
  the harness process.

DSH does offer a better path than any of the three, but it is not the free win
the shape suggests, and the difference is worth recording precisely:
**`@deepseek-ai/dsh-hooks-claude-code` runs an existing Claude Code `hooks.json`
(or a settings file's `hooks` key) during harness runs.** It supports
`UserPromptSubmit`, and `promptPayload` puts the text under `prompt`, which is
the field D-077's adapter already reads. So far, the same contract.

**But it does not read plain-text stdout.** `dsh-hook-protocol`'s
`parseHookOutput` keeps the trimmed output in a `stdout` field, and
`mergeHookOutputs` only ever pushes `out.additionalContext` into the context list.
Grep confirms `out.stdout` is never read outside the codec. `additionalContext`
is populated from exactly one place:

```js
const addCtx = str(hso, "additionalContext");   // hso = hookSpecificOutput
```

Claude Code itself does the opposite -- D-077 relies on it: plain-text stdout on
`UserPromptSubmit` is appended as context. So `--format claude-code` as shipped
injects **nothing** on DSH. The payload side matches, the output side does not.

That makes a third and fourth format necessary rather than a second hook:

| client | stdout expected |
|---|---|
| CodeWhale | `{"text": "<memory>\n\n<prompt>"}` |
| Claude Code | plain text |
| DSH (via `dsh-hooks-claude-code`) | `{"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext": "<memory>"}}` |

Note what stays constant across all three: the answer is the *memory block*, and
the prompt is never echoed. Only the envelope moves, which is why the adapter is
~20 lines and not a second implementation. The DSH form is Claude Code's own JSON
output shape -- the one Claude Code documents as an alternative to plain text,
which the bridge implements and D-077 chose not to use because plain text was
simpler there.

Wiring it is a `configPath` and a `--format dsh`:

```yaml
- name: '@deepseek-ai/dsh-hooks-claude-code'
  config:
    configPath: ./.dsh/hooks.json
```

**Status: not implemented.** This decision records the finding; adding the
branch is the next step if DSH support is wanted. The point of writing it down is
that "DSH runs Claude Code hooks" is true and insufficient -- a claim worth
testing against the codec before anyone ships it as a compatibility win.

A sibling package, `@deepseek-ai/dsh-hooks-codex`, bridges Codex hooks the same
way. Whether Codex's dialect uses plain stdout or a JSON field was not checked;
assume it needs the same verification.

A sibling package, `@deepseek-ai/dsh-hooks-codex`, does the same for Codex hooks
-- worth checking before writing a Codex hook off on the grounds that Codex has
no native one, though the Codex surface is still the weakest of the four.

### What "self-hosted" actually buys

All three hosts accept a marketplace you own:

- Claude Code: `.claude-plugin/marketplace.json` with one entry whose
  `source` is `"./"`, then `claude plugin marketplace add SparkofSpike/Brain4Agent`
  and `claude plugin install brain4agent@<marketplace>`. Updates follow the
  `version` in `plugin.json`, which is the same number `tests/test_version.py`
  already keeps in sync with `pyproject.toml`.
- Codex: `.agents/plugins/marketplace.json` in a repository, added with
  `codex plugin marketplace add`.
- CodeWhale: the existing `plugins install github:SparkofSpike/Brain4Agent`
  already tracks `main`, which D-071 records as the reason today's gap costs
  users nothing.

Nothing here needs a reviewer's approval, and none of it can be revoked by a
policy change. That is the argument for doing it first.

### Rejected

- **Submitting a stripped-down bundle to Anthropic's directory.** A listing that
  omits the hook and the MCP server misrepresents what the plugin does. Shipping
  a weaker artifact to get a badge is the trade D-071 already refused once.
- **Treating the three as one "marketplace support" line item.** They fail
  differently: CodeWhale freezes updates, Claude Code restricts components, Codex
  has no door. A document that says "marketplace: supported" would be false in
  three different ways.
- **Waiting on the CodeWhale issue (#18) before doing anything.** That issue
  governs one host. The other two paths are actionable today.

### Revisit when

- Anthropic's Verified status is obtained, or the component restriction for
  unverified organizations changes. Then the directory becomes viable for the
  full plugin, updates included.
- Codex publishes a submission path. Then re-run this survey before assuming the
  catalog shape.
- Upstream answers codewhale-hq/codewhale-plugin-marketplace#18 (D-071).
- A DSH-native bundle becomes worth building. That needs a decision about
  shipping TypeScript in a Python repository, which is a larger question than
  this one and is not answered here.

## D-080 DSH 0.4 shipped a decentralised market -- and it is the one we could enter

**Decision: D-079's DSH row was wrong as of 0.4.0-rc.2, and this is the first
host whose marketplace we can actually join.** Verified on the upgraded tree
(`@deepseek-ai/dsh` 0.4.0-rc.2, node v24.24.0), not from documentation.

### What changed

DSH 0.2.0-rc.2 had `@deepseek-ai/dsh-plugin-manager` and nothing else: install
was `pnpm add --registry`, and the word "marketplace" did not appear in the
compiled module. D-079 recorded that faithfully.

0.4.0-rc.2 adds four packages:

| package | role |
|---|---|
| `dsh-plugin-market` | host reader of the indexes a user configures |
| `dsh-plugin-market-index` | the format-1 validator and install-argument builder |
| `dsh-experimental-plugin-market-bundle` | a "Discover" tab that browses and installs |
| `dsh-client-ui-plugin-market` | the UI |

### It is not a directory, and that is the point

There is **no submission**. A user adds an index URL --
`https://example.com/index.json`, or `git+https://github.com/acme/plugins.git`,
optionally with `?path=...&ref=...`. DSH fetches it, validates it with
`parseMarketIndex`, and shows what it lists. Whoever publishes the index decides
what is in it.

So the three refusals D-079 catalogued do not apply here:

- no reviewer to satisfy, so the Verified-org component restriction that blocks
  Claude Code has no counterpart;
- no pinned-entry freeze, because the index names `name@version` and the
  registry serves whatever that resolves to;
- no vendor deciding who gets in.

The row in D-079's table is corrected: DSH takes an index you publish, and the
gate becomes the artifact, not the admission.

### The artifact gate is real, though

`MarketVersion.source` is either `{type: 'npm'}` or
`{type: 'git', url, commit, path?}`. `marketInstallTarget` turns the first into
`name@version` and the second into a commit-pinned `git+https` URL. Both end at
`pluginManager.installBundle`, which runs pnpm and then requires the package to
declare a DSH bundle: a `package.json` with a `dsh` key whose `bundle.patch`
points at a `cordis.patch.yml`. That is TypeScript host code running in the
harness process.

Brain4Agent is a Python library with a stdio MCP server. No npm package we could
publish satisfies that, so the index is open and the shelf is still out of reach
-- for the bundle *as a bundle*.

### Why this is still the best of the four

**The index format takes npm directly.** `source: {type: 'npm'}` means the
listed version installs with pnpm, which is exactly how someone installs the
`brain4agent` MCP CLI today. So the useful move is not "port Brain4Agent to
TypeScript" but "list a thin bundle whose patch registers an MCP server and the
hook we already ship". The bundle is small; the work it fronts is Python and
already written.

That is a design question worth a separate decision, and this one does not
presume the answer. What it settles is that **the entry exists** -- unlike
Claude Code's directory, DSH does not have to approve us first.

### Verified end to end

A hand-written format-1 index was parsed by the shipped validator and produced a
correct install target, run against the upgraded tree:

```
PARSE OK
plugins: brain4agent
 install target: {"spec":"brain4agent@0.5.0"}
```

The document carried `format: 1`, localized `title`/`description`, a declared
`metadata.categories.memory`, and one plugin with
`source: {type: 'npm'}`, `engines: {dsh: '>=0.4.0-rc.2'}`, `publishTimestamp`.
The validator accepted it and `marketInstallTarget` emitted `brain4agent@0.5.0`
-- the npm spec, not a git pin. Two mechanics worth remembering: `metadata`
declarations are required before a plugin may reference a category id, and
`marketInstallTarget` takes the version *object*, not `(name, versionString)`.

### Two more findings from the upgrade

**The hook bridge is no longer bundled.** 0.2 shipped
`@deepseek-ai/dsh-hooks-claude-code` in the tree; 0.4.0-rc.2 has 391 packages
under `@deepseek-ai` and not one is named `*hook*`. It still publishes at
0.4.0-rc.2 and installs on demand, which is the shape a plugin market makes
sensible: a bridge you opt into, not a dependency every profile carries.
`@deepseek-ai/dsh-hooks-codex` remains unpublished at this version, so Codex
hooks still cannot be verified here.

**D-077's contract finding survived the upgrade unchanged.** Re-checked against
`dsh-hook-protocol` 0.4.0-rc.2:

- `additionalContext` is read only from `hookSpecificOutput` -- still true;
- plain stdout is recorded in a `stdout` field -- still true;
- `mergeHookOutputs` never reads `out.stdout` -- still true.

So the `--format dsh` gap D-079 recorded is real on 0.4 too, and the reasoning
that DSH needs a JSON envelope where Claude Code takes plain text still holds.

### Rejected

- **Porting Brain4Agent to a TypeScript DSH bundle.** The retrieval core is
  Python, benchmarked in Python, and the whole point of the MCP server is that
  the language does not matter across the process boundary. A port would be a
  second implementation with no benchmark behind it.
- **Publishing an index that lists a bundle we have not built.** The validator
  cannot check that the package declares a bundle (`Generator obligations are
  unchecked` is in its own Known Limitations), so an index entry would install
  and then fail at enablement. Listing first and building later would put a
  broken entry in front of users.

### Built: the bundle is `integrations/dsh/`

The thin bundle this decision called for now exists. It is 2.6 KB across three
files and contains no JavaScript:

```
bundle/package.json    dsh.bundle.patch -> ./cordis.patch.yml
bundle/index.js        export {};
bundle/cordis.patch.yml one dsh-mcp-client row running the Python server
index/index.json       the format-1 index that lists it
```

Verified against the real host, in this order: `pnpm` installed the package into
a profile; DSH read `dsh.bundle.patch`; the patch applied; `--dump-config` showed
the `brain4agent-mcp` row with zero `skipping profile bundle` lines; and the
index parsed through `parseMarketIndex`, resolving to `brain4agent-dsh@0.5.0`.
`tests/test_dsh_bundle.py` (13 tests) runs both parsers so a format change fails
in CI rather than in somebody's Discover tab.

Two things that cost time and are worth remembering: node resolves
`node_modules` by walking *up* from the script directory, so a validation probe
has to live inside the DSH tree (and delete itself); and a stray `mcp-b4a` row
in `$DSH_HOME/cordis.patch.yml` registers the same server a second time under
`b4a__*`, which is D-031's ambiguity one layer down. The bundle replaces that
hand-written row, not adds to it.

### Revisit when
- `@deepseek-ai/dsh-hooks-codex` publishes at a version matching 0.4, so the
  Codex hook dialect can be verified rather than assumed.
- The DSH index format gains a way to point at a non-bundle MCP server. Then the
  artifact gate disappears and the Python server can be listed as-is.
