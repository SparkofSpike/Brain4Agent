"""Evidence for the caller to judge, instead of a verdict computed here.

Every cheap abstention signal was measured and all of them failed (see
docs/decisions.md D-008, D-012). At 95% of answerable queries kept, refusal
tops out around 10% for BM25 score, IDF coverage or unseen-word ratio, and 21%
for a logistic regression over thirteen features. A model reaches 89-100%, but
the caller is an agent that already has one, and paying for a second inference
to answer "is this relevant" is duplicate spend on the critical path.

So this module computes no verdict. It retrieves and reports what it can check
for free, including the one signal that correlates with an unanswerable
question: **a term the question treats as central that the corpus never
contains.** The caller decides what to do with that.

``missing_terms`` is the useful field, and it is a list of words rather than a
score on purpose: a caller can show it, log it, or ignore it, and a human can
read it without knowing what a BM25 score of 13.4 means.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Protocol

from brain4agent.tokenize import INTERROGATIVES as _INTERROGATIVE
from brain4agent.tokenize import load_jieba, word_tokens

# Question terms that are structural rather than about the answer. Reporting
# "什么" as missing would be true of every question and useless.
#
# The set now lives in tokenize.py because the query-side tokeniser uses the
# same definition to drop interrogatives from matching (D-037). One list, two
# jobs: if they ever diverge, a word can be excluded from the report while still
# steering the ranking.

_FILLER = frozenset("的了是在和与就都而及或吧呢吗啊呀哦嗯我你他她它这那一个们")

# Part-of-speech tags worth reporting as missing.
#
# Without this filter the top-1 keep rate was 0.325 -- 27 false refusals out of
# 40 answerable questions -- because "直接", "应该", "不是", "哪几个" and "最终"
# are in plenty of *questions* and in no *corpus*. They are the grammar of
# asking, not the content of an answer. Only nominals and things that look like
# names can plausibly be the thing a question is missing.
_CONTENT_POS = frozenset(
    {
        "n",  # 名词
        "nr",  # 人名
        "ns",  # 地名
        "nt",  # 机构团体
        "nz",  # 其他专名
        "ng",
        "nl",
        "eng",  # 英文
        "vn",  # 动词性名词：测试、查询
        "an",  # 形容词性名词
    }
)

# Upper bound on the store's term -> session-frequency memo (D-075). A long-lived
# MCP server answers queries forever, and every new question can bring words the
# memo has not seen; without a cap it would grow with the number of distinct
# query terms ever asked. At the bound the memo is emptied rather than evicted
# entry by entry: the next query refills the handful of terms it needs, and the
# bookkeeping stays a plain dict. LoCoMo's 1540 queries use 1964 distinct terms,
# so the cap sits above the whole benchmark vocabulary.
TERM_DF_CACHE_MAX = 4096


class _MemoryLike(Protocol):
    id: str
    session_id: str
    content: str


@dataclass(frozen=True, slots=True)
class Evidence:
    """One retrieved session, with the checks a caller can act on.

    ``coverage`` is the share of the question's IDF-weighted terms present in
    this session. ``missing_terms`` is what *this session* does not contain --
    which explains why it is ranked where it is, but is not by itself evidence
    that the memory is absent. A session missing 用户 is normal; the corpus
    knowing 用户 somewhere else means the concept is not unknown.

    ``memory`` is the session's first turn, kept so a caller has something to
    show; ``matched_memory_id`` names the memory row the retrieval is credited
    to (the replacement, if the hit was superseded). The two differ whenever the
    match is not on the opening turn.
    """

    memory: _MemoryLike
    # A ranking score, not a comparable quantity. It is BM25's own score scaled by
    # the phrase and proximity bonuses, so it can be up to (1 + PROXIMITY_BONUS)
    # times the raw BM25 value and its magnitude depends on the query's shape --
    # a keyword lookup gets no proximity factor at all (D-042). Useful for
    # ordering and for `coverage`-style ratios within one result; meaningless as
    # an absolute threshold or as a comparison across queries. D-008 is why.
    score: float
    coverage: float
    missing_terms: list[str] = field(default_factory=list)
    # Memories whose text is close enough to this one that they may be saying the
    # same thing. Reported, not resolved: the caller has a model and can read both
    # and decide. Silently merging would be irreversible and this store has no
    # standing to make that call. Search never fills this in -- the corpus-wide
    # scan costs more than a query (D-028). Call MemoryStore.duplicates_of(id).
    possible_duplicates: list[str] = field(default_factory=list)
    # The memory row this session's retrieval is credited to -- not necessarily
    # ``memory``, which is the session's first turn kept for readability. On a
    # superseded hit this is the replacement: the score belongs to the old row,
    # but the credit belongs to the row that is current. Kept after
    # ``possible_duplicates`` so the fifth positional field does not change.
    matched_memory_id: str = ""
    # The memory whose text produced ``score``. Empty when the hit was not
    # redirected, because then it is ``matched_memory_id`` and saying so twice
    # would be noise. On a superseded hit this names the *old* row: D-027 keeps
    # its score, and a caller looking at ``score 7.49`` beside ``coverage 0.00``
    # needs to know which memory earned the number (D-045).
    score_source: str = ""

    @property
    def session_id(self) -> str:
        return self.memory.session_id


@dataclass(frozen=True, slots=True)
class SearchResult:
    """What the memory system hands back.

    ``corpus_missing`` is the strong signal: terms the question treats as
    central that appear nowhere in the entire stored corpus. A session
    missing them is irrelevant; the brain missing them is an answer.

    Keeping this separate from ``Evidence.missing_terms`` matters. Conflating
    the two produced 16 false refusals out of 40, because 用户 and 记忆 are
    absent from most individual sessions and present in the corpus.
    """

    query: str
    evidence: list[Evidence]
    corpus_terms: int
    sessions_searched: int
    corpus_missing: list[str] = field(default_factory=list)
    # How many sessions each query term appears in. An agent that gets a pile of
    # near-identical memories can read this and learn that its two words are too
    # common -- GEO appears in 42 sessions, so the query needs a third word, not
    # a better ranking. Reported as a count, not advice (D-039).
    term_frequencies: dict[str, int] = field(default_factory=dict)
    # Words the top sessions use that the query did not. A query of two words
    # often needs a third to separate same-topic memories; these are the
    # candidates the corpus itself offers (D-040).
    related_terms: list[str] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return not self.evidence

    def best(self) -> Evidence | None:
        return self.evidence[0] if self.evidence else None


@dataclass(frozen=True, slots=True)
class JudgedResult:
    """A search plus a hosted judge's opinion, with the distinction kept.

    ``verdict`` is one of:

    - ``found``     -- the judge accepted a session; ``found`` returns it
    - ``not_found`` -- every checked session was rejected
    - ``uncertain`` -- the judge failed for at least one; the answer is unknown

    The third state exists because a judge that cannot be reached is not the
    same as a memory that does not exist. A caller that treats them the same
    will tell a user "I never recorded this" during an outage.
    """

    result: SearchResult
    kept: list[Evidence]
    verdict: str
    checks: int

    @property
    def found(self) -> Evidence | None:
        return self.kept[0] if self.kept else None

    @property
    def certainty(self) -> str:
        return self.verdict


def _is_entity_like(term: str) -> bool:
    """Fallback heuristic when jieba is absent.

    No dictionary means no POS tags, so length and filler content are all there
    is to go on. Noisier than the jieba path, and documented as such rather than
    quietly degraded.
    """
    return len(term) > 1 and term not in _INTERROGATIVE and not all(ch in _FILLER for ch in term)


def content_words(text: str) -> list[str]:
    """Nominals and names from the question, in order.

    Uses jieba's POS tagger when available. A long digit-bearing token is kept
    even though it tags as ``m``: an IP address or a version number is exactly
    the kind of thing whose absence is worth reporting.
    """
    jieba = load_jieba()
    if jieba is None:
        return [t for t in word_tokens(text) if _is_entity_like(t)]

    # This import is a second, separate cold start: jieba itself is loaded when
    # the store opens, but posseg builds its word/tag table on first use. Three
    # cold processes: 387.9 / 405.4 / 413.0 ms for `import jieba.posseg` alone --
    # on top of the 789.9 / 799.2 / 809.8 ms the main dict already costs.
    # (cProfile reports 790 ms for this import and blames `load_word_tag`'s
    # 349,046 byte decodes; that is profiler accounting on a C-level loop, not
    # the import's real cost. Trust the wall clock.)
    # It lands on the query clock, not on open, and in an incremental-index
    # profile it looks exactly like a rebuild that should not be happening. It
    # is not: a resident process pays it once, and the POS filter is not
    # optional -- dropping it takes keep_rate from 0.875 to 0.325 (D-018). Do
    # not move this to module scope: that would put the cost on every process that
    # imports the package, including ones that never search.
    import jieba.posseg as pseg

    out: list[str] = []
    for word, flag in pseg.cut(text):
        w = word.strip().lower()
        if not w or w.isspace():
            continue
        long_number = flag == "m" and len(w) >= 3 and any(ch.isdigit() for ch in w)
        if flag in _CONTENT_POS or long_number:
            out.append(w)
    return out


# Backwards-compatible alias: the function was private before the graph
# needed it from another module.
_content_words = content_words


def question_terms(query: str) -> list[str]:
    """Content terms of the question, longest first.

    Longest first because the more specific term is the more informative
    absence: for 数据库 what matters is that no session contains it, not that
    数据 appears somewhere.
    """
    terms = [t for t in content_words(query) if t not in _INTERROGATIVE and t not in _FILLER]
    seen: set[str] = set()
    unique = [t for t in terms if not (t in seen or seen.add(t))]
    return sorted(unique, key=len, reverse=True)


@lru_cache(maxsize=256)
def _session_words(text: str) -> tuple[str, ...]:
    """Words of one session, cached by text.

    Re-segmenting the same two sessions on every query was 10 ms of a 24 ms
    lookup. Keyed by text rather than session id so a session that changes does
    not reuse a stale entry; 300 characters is enough to see what a memory is
    about without paying for the tail.
    """
    return tuple(word_tokens(text[:300]))


def build_evidence(
    *,
    query: str,
    hits: list[tuple[str, float]],
    by_session: dict[str, list[_MemoryLike]],
    session_text: dict[str, str],
    id_to_session: dict[str, str],
    sessions_searched: int,
    top_k: int,
    score_sources: dict[str, str] | None = None,
    corpus_texts: list[str] | None = None,
    term_df_cache: dict[str, int] | None = None,
) -> SearchResult:
    """Turn ranked memory ids into ranked session evidence.

    Presence is checked by substring, not by token set. For the question this
    answers -- does the corpus contain the word 数据库 -- substring matching is
    both exact and cheap, and it avoids tokenising the whole corpus on every
    search. Tokenising for presence would also be wrong in the other direction:
    a session containing 数据 and 存量 separately is not a session about
    数据库, but a bag of bigrams says it is.

    ``corpus_texts`` is the *whole* corpus, and it differs from ``by_session``
    only under a dated read. Those two questions must not be answered from the
    same text: "does the store hold this word anywhere" is a fact about the
    corpus, while "was it present at that instant" is a fact about an era.
    Computing ``corpus_missing`` from the era turned a future-dated memory into
    "the corpus has never contained 主库" -- a confident false refusal, the exact
    failure class D-018 spent 27 false abstentions to name. So the era decides
    ranking, coverage and per-session ``missing_terms``; the full corpus decides
    ``corpus_missing`` and nothing else.

    ``term_df_cache`` is an optional memo of term -> number of sessions in
    ``session_text`` that contain it. ``MemoryStore`` owns one for its undated
    view and empties it on every write that changes that view; a count is a pure
    function of the view, so a hit is the answer the scan would have produced. It
    is ignored on the dated path, where ``session_text`` is an era rebuilt for
    the call and no cross-query view exists (D-075).
    """
    q_terms = question_terms(query)

    # Computed before the empty-hits early return. "Nothing matched" and "the
    # corpus has never contained 数据库" are different answers, and the second is
    # what explains the first -- dropping it exactly when nothing matched threw
    # away the only useful part of an empty result.
    #
    # Checked once against the joined corpus, not per session: 用户 missing from
    # one session says nothing, 用户 missing from every session says everything.
    texts = list(session_text.values())
    # Frequency stays inside the era, unlike ``corpus_missing``: it exists to
    # explain this ranking, and a count drawn from memories the ranking refused
    # to consider reads as a contradiction ("freq 3" beside "no session shares
    # a term"). Under a dated read 0 is the meaningful number -- it says the
    # words are absent here, not that they are absent from the store.
    #
    # It is also counted first because on the undated path it already answers
    # the two questions below. A question term holds no newline (it comes from
    # a word tokeniser), so it occurs in the joined corpus if and only if some
    # session holds it -- which is exactly what this count just measured. The
    # join copied the whole store into one string on every query only to be
    # scanned again for ``corpus_missing``, and ``corpus_terms`` walked every
    # session per term a second time for a number this dict already holds.
    if term_df_cache is not None and corpus_texts is None:
        term_frequencies: dict[str, int] = {}
        for t in q_terms:
            d = term_df_cache.get(t)
            if d is None:
                d = sum(1 for x in texts if t in x)
                if len(term_df_cache) >= TERM_DF_CACHE_MAX:
                    term_df_cache.clear()
                term_df_cache[t] = d
            term_frequencies[t] = d
    else:
        term_frequencies = {t: sum(1 for x in texts if t in x) for t in q_terms}
    if corpus_texts is None:
        corpus_missing = [t for t in q_terms if not term_frequencies[t]]
    else:
        # A dated read is the one place the two inputs differ on purpose: the
        # era decides the frequencies, the full corpus decides this (see the
        # docstring). The join stays for that path alone.
        joined = "\n".join(corpus_texts)
        corpus_missing = [t for t in q_terms if t not in joined]

    if not hits:
        return SearchResult(
            query=query,
            evidence=[],
            corpus_terms=0,
            sessions_searched=sessions_searched,
            corpus_missing=corpus_missing,
            term_frequencies=term_frequencies,
        )

    n_sessions = len(by_session) or 1

    # Memoised. idf(term) is called once per query term for the weight total and
    # again for every evidence row's coverage, so the same term was rescanned up
    # to top_k+1 times over the whole corpus. Measured: build_evidence was 10.9 ms
    # of a 13.8 ms query, and almost all of it was re-walking texts looking for
    # words it had already looked for.
    _df_cache: dict[str, int] = dict(term_frequencies)

    def idf(term: str) -> float:
        d = _df_cache.get(term)
        if d is None:
            d = sum(1 for t in texts if term in t)
            _df_cache[term] = d
        return math.log(1.0 + (n_sessions - d + 0.5) / (d + 0.5))

    total_weight = sum(idf(t) for t in q_terms) or 1.0

    evidence: list[Evidence] = []
    seen: set[str] = set()
    for memory_id, score in hits:
        sid = id_to_session.get(memory_id)
        if sid is None or sid in seen:
            continue
        seen.add(sid)

        text = session_text.get(sid, "")
        present = [t for t in q_terms if t in text]
        missing = [t for t in q_terms if t not in text]
        covered = sum(idf(t) for t in present)

        first = by_session[sid][0]
        evidence.append(
            Evidence(
                memory=first,
                score=score,
                coverage=round(covered / total_weight, 4),
                missing_terms=missing,
                matched_memory_id=memory_id,
                score_source=(score_sources or {}).get(memory_id, ""),
            )
        )
        if len(evidence) >= top_k:
            break

    # How many question terms the era holds at all: a frequency above zero.
    corpus_terms = sum(1 for t in q_terms if term_frequencies[t])
    related_terms: list[str] = []
    if evidence:
        counts: Counter[str] = Counter()
        q_set = set(q_terms)
        for row in evidence[:2]:
            text = session_text.get(row.session_id, "")
            for word in _session_words(text):
                if len(word) < 2 or word in q_set:
                    continue
                if word in _FILLER or word in _INTERROGATIVE:
                    continue
                if not any(ch.isalpha() for ch in word):
                    continue
                counts[word] += 1
        related_terms = [word for word, _ in counts.most_common(5)]
    return SearchResult(
        query=query,
        evidence=evidence,
        corpus_terms=corpus_terms,
        sessions_searched=sessions_searched,
        corpus_missing=corpus_missing,
        term_frequencies=term_frequencies,
        related_terms=related_terms,
    )


def describe(result: SearchResult) -> str:
    """Human-readable summary of a search."""
    freq = ""
    if result.term_frequencies:
        freq = "  term frequency: " + ", ".join(
            f"{t}={n}" for t, n in result.term_frequencies.items()
        )
    if result.empty:
        line = f"no evidence for {result.query!r}"
        if result.corpus_missing:
            line += f"\n  corpus has no: {', '.join(result.corpus_missing)}"
        if freq:
            line += "\n" + freq
        return line
    lines = [f"{len(result.evidence)} sessions for {result.query!r}"]
    if result.corpus_missing:
        lines.append(f"  corpus has no: {', '.join(result.corpus_missing)}")
    if freq:
        lines.append(freq)
    for e in result.evidence:
        missing = f"  session lacks: {', '.join(e.missing_terms)}" if e.missing_terms else ""
        lines.append(f"  [{e.score:5.2f} cov={e.coverage:.2f}] {e.session_id}{missing}")
    return "\n".join(lines)
