"""The store: one SQLite file, an in-memory BM25 index on top.

Why SQLite plus an in-memory index, rather than SQLite FTS5 alone:

FTS5's tokeniser cannot be replaced from Python -- registering a custom tokeniser
needs a C extension -- and the default `unicode61` treats a run of Han characters
as a single token, so 婵帊缍嬮幎鏇狀焾 never matches a query for 閹舵洜顭? The workaround used
elsewhere is to store pre-spaced text, which then has to be maintained by
triggers and kept in step with every write.

An in-memory index sidesteps all of that: the text is stored verbatim, the index
is built at open time, and the ranking is the same BM25 the benchmark measured.
The trade is that memory grows with corpus size, which is fine for a personal
agent brain and is the point at which this design should be revisited rather
than patched.

Sessions are the unit of retrieval, not turns. An answer is often spread across
an exchange, and judging one turn in isolation produced far more false
abstentions in the benchmark.
"""

from __future__ import annotations

import sqlite3
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from dataclasses import replace as dc_replace
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

from brain4agent.evidence import Evidence, JudgedResult, SearchResult, build_evidence
from brain4agent.extract import Extractor
from brain4agent.simhash import DEFAULT_THRESHOLD, near_duplicate
from brain4agent.simhash import fingerprint as simhash_of
from brain4agent.tokenize import (
    BM25,
    both_tokens,
    load_jieba,
    query_tokens,
    stem_term,
    tokenize,
)


def _tokenizers() -> tuple[Callable[[str], list[str]], Callable[[str], list[str]]]:
    """Index-side and query-side tokenisers, chosen by what is installed.

    With jieba: index with bigrams *and* words, query with words minus
    interrogatives. Measured at hit@1 0.925 / MRR 0.940 for the tokeniser split
    (bench/zh/indexing_probe.py), and 0.950 / 0.960 once 閸濐亙閲?娑撹桨绮堟稊?閸濐亪鍣?stop
    steering the ranking (bench/zh/tuning_probe.py).

    The query side also drops English stopwords and folds English inflections
    (D-041). Both are no-ops for Han text -- the stoplist holds no Han token and
    ``stem_term`` refuses non-ASCII -- so the Chinese number above is unchanged.

    Without jieba: bigrams on both sides. Worse, but working -- which is the
    whole reason jieba is an extra and not a dependency. Session folding still
    applies there, so the fallback measures 0.875 hit@1, not 0.825.
    """
    if load_jieba() is None:
        return tokenize, tokenize
    return both_tokens, query_tokens


@lru_cache(maxsize=1)
def _cached_tokenizers() -> tuple[Callable[[str], list[str]], Callable[[str], list[str]]]:
    return _tokenizers()


# A turn of conversation is not a document. Past this, something upstream is
# wrong (a whole file pasted in, a log dump) and a loud error beats a memory that
# silently costs seconds per write.
MAX_CONTENT_CHARS = 100_000

# Below this store size the bulk-deletion guard stands down. It exists to stop a
# large store from being emptied by one bad floor, and on a store of nine rows the
# guard would only block the legitimate case of deleting one. The cliff it guards
# against needs a corpus big enough to have uniform weights, which a fresh store
# does not.
MIN_ROWS_FOR_GUARD = 10

# How many archived rows the graveyard may hold. A fixed ceiling, not a fraction
# of the store: every formula tied to the store size was wrong in a way that took
# a measurement to see.
#
# - A cap on the *current* live count collapses exactly when the archive fills:
#   prune 100 rows down to 1 and a cap of 10 refuses the 99 tombstones the prune
#   just made, so the undo it exists for is impossible.
# - A cap on the *high-water* mark grows with the archive it is supposed to
#   bound: each prune raises the mark, the mark raises the cap, and nothing ever
#   expires (measured: 100 rows -> grave 99 -> cap 200 -> grave 499 -> cap 602).
#
# 1000 rows is chosen so a single mistaken bulk delete of a normal store still
# fits (the real store is 3014 rows at 146 chars / 3.8 MB, so 1000 tombstones are
# ~1.3 MB -- a bounded cost), while a prune loop that runs for years expires its
# oldest tombstones and stops growing. Raise it if records get much smaller.
GRAVEYARD_CAP = 1000

# When to suggest compaction, and when it is not worth saying so. Both must be
# met. Only the ratio fires on a tiny store deleting a few rows; only the byte
# floor fires on a huge store with a little slack.
#
# Measured over store sizes and prune ratios (rows -> keep):
#
#     rows  keep  free_ratio  free_bytes
#      100    10       31.1%      0.05 MB
#      300    30       39.7%      0.20 MB
#     1000   100       42.5%      0.66 MB
#     3000   300       74.1%      3.43 MB
#
# A 1 MB floor was tried first and would have left the 1000-row case silent at
# 0.66 MB -- a store that had legitimately dropped 90% of itself. 256 KB is the
# smallest floor that still ignores the 100-row case, while firing on every
# prune that actually removed most of a store. A never-deleted store sits at
# freelist 0 regardless of size, so the false-positive rate stays zero.
COMPACT_HINT_MIN_RATIO = 0.30
COMPACT_HINT_MIN_BYTES = 256 * 1024

# How much a retrieval raises a memory's reinforcement weight. One hit is worth
# two decay passes at the shipped 0.95 factor, which is the whole point: without
# a caller, ``reinforce`` never ran and the real store's 2999 rows all sat at the
# default 0.5, so 45 decay passes dropped every row under the prune floor at once.
# With retrieval reinforcing, the distinction decay has to make -- used versus
# unused -- is one it can actually make (D-056).
REINFORCE_DELTA = 0.03

# How much the second and third best turns of a session add to its score. The
# best turn leads; the next two carry the evidence that the question's words
# co-occur in one conversation rather than one lucky turn. Swept 0.0-1.5 on the
# Chinese benchmark: 0.5 gave hit@1 0.9500 / MRR 0.9600 against 0.9250 / 0.9404
# for max-only, and the curve is flat from 0.1 to 1.5 -- this is a plateau, not
# a fitted point (bench/zh/tuning_probe.py).
SESSION_FOLD_BETA = 0.5

# How much an adjacent pair of English words is worth when the document contains
# the same pair in the same order. A name like "pottery class" or "mental
# health" is one thing, and BM25 discards the adjacency. Swept 0.0-0.5 on LoCoMo
# through the store: hit@1 0.6702 -> 0.6826 and MRR 0.7712 -> 0.7784 at 0.3,
# with hit@5 flat and hit@10 down one question (0.9556 -> 0.9549, both far above
# the 0.9484 this benchmark started at). Chinese is unaffected by construction --
# character bigrams already index adjacency there, and only ASCII word pairs are
# collected (D-041).
PHRASE_BONUS = 0.3

# How much a query's terms clustering in one passage is worth. Multiplicative:
# a document gains at most this factor, so 0.0 is exactly the pre-D-042 score.
# The signal is the fraction of distinct query terms sharing a window of
# PROXIMITY_WINDOW tokens -- where the words are, not whether the session
# contains them. Full-document coverage was flat or worse on this benchmark
# (D-041); local coverage is not (D-042). Shipped: LoCoMo hit@1 0.6826 -> 0.7054,
# hit@5 0.9020 -> 0.9086, MRR 0.7784 -> 0.7921, hit@10 unchanged. The 5x6 grid
# behind the constant is in bench/locomo/proximity_sweep.py: every cell scored
# above the baseline, and the plateau runs from window 30 to 60 at alpha 1 to 3.
# That grid re-ranked a top-10 window per query and had no five-term floor, so it
# reports 0.7080 -- an undercount. Through the store, which re-ranks all 272
# candidates, the same alpha scores 0.7100; with the term floor on (what ships)
# it is 0.7054. So the floor costs 0.0046, not the 0.0026 the grid implied. Both
# rows are in bench/locomo/floor_attribution_probe.py.
PROXIMITY_BONUS = 1.5

# Index tokens, not characters. 40 is roughly one long LoCoMo turn, which is the
# passage a question about a single event names, and it sits inside a 12-cell
# plateau (window 30-60, alpha 1-3) whose whole span is 0.0058 hit@1 while every
# cell in it beats the baseline by at least 0.0196. So the value inside that
# block is a rounding decision, not a fitted peak -- the same argument D-037
# makes for SESSION_FOLD_BETA. The same constant is the unit of the length floor
# in BM25._apply_proximity: shorter documents have no passage to measure. Chinese
# never reaches it -- only ASCII words take part.
PROXIMITY_WINDOW = 40

# Distinct ASCII query terms a question needs before the signal is trusted. Two
# to four words is a keyword lookup, not a question: on a full snapshot of the
# real store the bonus cost hit@1 0.4867 -> 0.4067 across 2-, 3- and 4-word
# buckets, and the largest real-store query has four terms while LoCoMo's median
# question has five. 5 is the boundary where no real-store query qualifies and
# 64.7% of LoCoMo's do (bench/term_count_probe.py, D-042). With the floor the
# shipped configuration matches "proximity off" in every column on that store.
PROXIMITY_MIN_TERMS = 5

# The length floor, in index tokens. 0 means "three windows", which is the rule
# that ships: a document with no passage to speak of gets no bonus. Measured by
# switching it off (bench/guard_attribution_probe.py): PrecisionMemBench drops
# 74/77 -> 73/77, because a one-sentence belief then earns a multiplier large
# enough to outvote BM25 (D-042). Here as a knob rather than a literal so that
# cost stays measurable.
PROXIMITY_MIN_DOC_TOKENS = 0


SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id          TEXT PRIMARY KEY,
    session_id  TEXT NOT NULL,
    role        TEXT NOT NULL,
    content     TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    tokens      TEXT NOT NULL DEFAULT '',
    kind        TEXT NOT NULL DEFAULT 'raw',
    importance  REAL NOT NULL DEFAULT 0.5,
    entities    TEXT NOT NULL DEFAULT '',
    source_text TEXT,
    tags        TEXT NOT NULL DEFAULT '',
    superseded_by TEXT,
    refs        TEXT NOT NULL DEFAULT '',
    fingerprint INTEGER NOT NULL DEFAULT 0,
    accesses    INTEGER NOT NULL DEFAULT 0,
    weight      REAL NOT NULL DEFAULT 0.5,
    valid_from  TEXT NOT NULL DEFAULT '',
    valid_to    TEXT,
    known_from  TEXT NOT NULL DEFAULT '',
    known_to    TEXT,
    writer      TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_memories_session ON memories(session_id);
CREATE INDEX IF NOT EXISTS idx_memories_created ON memories(created_at);
-- Deleted rows land here instead of vanishing. Forgetting is meant to free the
-- index, not to destroy the only copy of something a user might want back, and
-- every delete path in this file used to be irreversible. The columns are the
-- memories row verbatim plus why and when it went.
CREATE TABLE IF NOT EXISTS graveyard (
    seq         INTEGER PRIMARY KEY AUTOINCREMENT,
    id          TEXT NOT NULL UNIQUE,
    session_id  TEXT NOT NULL,
    role        TEXT NOT NULL,
    content     TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    tokens      TEXT NOT NULL DEFAULT '',
    kind        TEXT NOT NULL DEFAULT 'raw',
    importance  REAL NOT NULL DEFAULT 0.5,
    entities    TEXT NOT NULL DEFAULT '',
    source_text TEXT,
    tags        TEXT NOT NULL DEFAULT '',
    superseded_by TEXT,
    refs        TEXT NOT NULL DEFAULT '',
    fingerprint INTEGER NOT NULL DEFAULT 0,
    accesses    INTEGER NOT NULL DEFAULT 0,
    weight      REAL NOT NULL DEFAULT 0.5,
    valid_from  TEXT NOT NULL DEFAULT '',
    valid_to    TEXT,
    known_from  TEXT NOT NULL DEFAULT '',
    known_to    TEXT,
    writer      TEXT NOT NULL DEFAULT '',
    deleted_at  TEXT NOT NULL,
    reason      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_graveyard_session ON graveyard(session_id);
CREATE INDEX IF NOT EXISTS idx_graveyard_deleted ON graveyard(deleted_at);
"""


@dataclass(frozen=True, slots=True)
class Memory:
    """One stored item.

    ``content`` is what gets indexed and returned. For a raw turn it is the turn
    itself; for an extracted memory it is the distilled sentence, with the
    original turn kept in ``source_text`` for traceability.
    """

    id: str
    session_id: str
    role: str
    content: str
    created_at: str
    kind: str = "raw"
    importance: float = 0.5
    entities: tuple[str, ...] = ()
    source_text: str | None = None
    # Labels the caller attaches at write time: which scope a memory belongs to,
    # what kind of thing it is. Retrieval can filter on them without reading a
    # single word, which is how a bag of text learns to stay out of the results.
    tags: tuple[str, ...] = ()
    # Set when a later memory replaces this one. A superseded memory must not
    # surface: it is not wrong, it is out of date, and returning it silently is
    # how a memory system makes an agent confidently misinformed.
    superseded_by: str | None = None
    # Other memories this one points at. A relation memory is useless without its
    # participants: asking about a dependency returns the relation, and the thing
    # depended on is exactly what the asker needs next. Expansion is opt-in at
    # search time because it trades precision for completeness.
    refs: tuple[str, ...] = ()
    # SimHash of the content. Two memories with fingerprints a few bits apart are
    # probably saying the same thing; the store reports that, it does not act on
    # it. See simhash.py.
    fingerprint: int = 0
    # How many times a search has returned this memory. Recorded, not yet used for
    # ranking -- reinforcement needs evidence first, and there is none yet.
    accesses: int = 0
    # Reinforcement weight, 0..1. Starts at `importance`, rises a little each time
    # the memory is retrieved, falls when decay() runs. Retrieval does not use it
    # unless a caller passes `weight_blend`; the default path is unchanged.
    weight: float = 0.5
    # When this memory was true, and when it stopped being true. Supersession
    # already withholds a replaced memory; the window is what lets a question
    # dated before the replacement get the old answer instead of nothing.
    # `valid_from` defaults to ``created_at``; an empty ``valid_to`` means the
    # memory is still current. Half-open: [valid_from, valid_to).
    valid_from: str = ""
    valid_to: str | None = None
    # The transaction axis: when this store came to hold the belief, and when it
    # stopped holding it. ``valid_*`` is about the world; ``known_*`` is about
    # us. A fact backdated to January but written down in August has a valid
    # window opening in January and a transaction window opening in August.
    # Without the second pair a store can only answer "what is true now" and
    # "what was true then", never "what did we believe then" -- and a caller
    # auditing its own history is asking the third question.
    # `known_from` defaults to ``created_at``; an empty ``known_to`` means the
    # store still holds the belief. Half-open: [known_from, known_to).
    known_from: str = ""
    known_to: str | None = None
    # Who wrote this memory: the calling agent's own name, not the user in the
    # text. One store is shared by several agents (000, 007, ...), and a reader
    # needs to tell whose claim it is. Empty when the caller gave none -- rows
    # written before this column existed, and callers that never pass it.
    writer: str = ""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _as_dt(value: str | None) -> datetime | None:
    """Parse an instant, or None when it is not one.

    None rather than an exception because two different callers want opposite
    things from a bad timestamp. A caller *supplying* one should be told it is
    wrong; a row already in the database that holds ``yesterday-ish`` must not
    become invisible, because a formatting mistake turning into data loss is the
    failure this project refuses.
    """
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value.strip())
    except ValueError:
        return None
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def _instant(value: str) -> str:
    """Normalise a caller-supplied instant to a comparable UTC ISO string.

    Fully normalised on purpose: ``2026-01-15`` and ``2026-01-15T00:00:00+00:00``
    name the same instant but do not compare as strings in the order a human
    means, and every window comparison here is a string comparison. A bare date
    is read as midnight UTC -- the only reading that needs no timezone guess.
    """
    dt = _as_dt(value)
    if dt is None:
        raise ValueError(f"not an ISO instant: {value!r}")
    return dt.isoformat(timespec="seconds")


class MemoryStore:
    """Add memories, search them, get evidence back.

    Typical use::

        store = MemoryStore("brain.db")
        sid = store.new_session()
        store.add("娑擃厽鏋冮弻銉嚄閹兼粈绗夐崚鎷岊唶韫?, session_id=sid, role="user")
        store.add("閺嶇懓娲滈崷?keywords.py 缁?443 鐞?, session_id=sid, role="assistant")

        result = store.search("娑擃厽鏋冮弻銉嚄娑撹桨绮堟稊鍫熸偝娑撳秴鍩?)
        for e in result.evidence:
            print(e.memory.content, e.coverage, e.missing_terms)
    """

    def __init__(
        self,
        path: str | Path = "brain.db",
        *,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
        extractor: Extractor | None = None,
    ) -> None:
        self.path = Path(path)
        self._k1 = bm25_k1
        self._b = bm25_b
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(self.path))
        # WAL: access counters are written on every search, and the default
        # rollback journal fsyncs the whole file per commit -- measured 2.5 ms
        # per single-row UPDATE, which dominated a 13 ms query. WAL makes the
        # same write ~0.05 ms. It also allows a reader and a writer at once,
        # which matters for an MCP server serving one agent while a CLI reads.
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.executescript(SCHEMA)
        self._migrate(self._db)
        self._db.commit()
        self._index = BM25()
        self._by_session: dict[str, list[Memory]] = {}
        self._session_text: dict[str, str] = {}
        # Term -> number of sessions in ``_session_text`` containing it. Filled
        # by build_evidence on the undated path and dropped whenever that view
        # changes: ``_reload`` and ``add`` are the only writers (D-075).
        self._term_df: dict[str, int] = {}
        self._id_to_session: dict[str, str] = {}
        self._dirty = False
        # A depth, not a flag: nested batch() blocks must not let the inner exit
        # commit what the outer one is still accumulating.
        self._defer_depth = 0
        self._data_version = 0
        self._extractor: Extractor | None = extractor
        self._extractor_resolved = extractor is not None
        # Off by default: every published benchmark number was measured with
        # retrieval not writing weight. Turn it on (CLI --reinforce, or the
        # MCP server's BRAIN4AGENT_REINFORCE=1) when you intend to run decay.
        self.reinforce_on_search = False
        self._reload()

    @property
    def _defer_commit(self) -> bool:
        return self._defer_depth > 0

    # -- lifecycle ---------------------------------------------------------

    @staticmethod
    def _migrate(db: sqlite3.Connection) -> None:
        """Add columns that older databases predate.

        ``tokens`` caches the index-side tokenisation. Without it every rebuild
        re-segments the whole corpus: 30 ms of jieba for a hundred-odd turns, and
        a rebuild happens after every write. Storing the result makes rebuilding
        a counting exercise instead.
        """
        cols = {row[1] for row in db.execute("PRAGMA table_info(memories)")}
        if "tokens" not in cols:
            db.execute("ALTER TABLE memories ADD COLUMN tokens TEXT NOT NULL DEFAULT ''")
        # Memory structure arrived later. Existing rows are raw turns with
        # neutral importance, which is exactly what they are.
        for column, ddl in (
            ("kind", "ALTER TABLE memories ADD COLUMN kind TEXT NOT NULL DEFAULT 'raw'"),
            ("importance", "ALTER TABLE memories ADD COLUMN importance REAL NOT NULL DEFAULT 0.5"),
            ("entities", "ALTER TABLE memories ADD COLUMN entities TEXT NOT NULL DEFAULT ''"),
            ("source_text", "ALTER TABLE memories ADD COLUMN source_text TEXT"),
            # Tags and supersession: a memory that predates them is unlabelled and
            # current, which is what an empty string and a NULL mean here.
            ("tags", "ALTER TABLE memories ADD COLUMN tags TEXT NOT NULL DEFAULT ''"),
            ("superseded_by", "ALTER TABLE memories ADD COLUMN superseded_by TEXT"),
            ("refs", "ALTER TABLE memories ADD COLUMN refs TEXT NOT NULL DEFAULT ''"),
            (
                "fingerprint",
                "ALTER TABLE memories ADD COLUMN fingerprint INTEGER NOT NULL DEFAULT 0",
            ),
            ("accesses", "ALTER TABLE memories ADD COLUMN accesses INTEGER NOT NULL DEFAULT 0"),
            ("weight", "ALTER TABLE memories ADD COLUMN weight REAL NOT NULL DEFAULT 0.5"),
            # The validity window. A row written before it opens exactly where it
            # already said it was written and never closes: that is what "this
            # has been true since I recorded it" means for a fact nobody revised.
            # The empty-string default is the value the backfill below replaces,
            # because a column default cannot reference another column.
            ("valid_from", "ALTER TABLE memories ADD COLUMN valid_from TEXT NOT NULL DEFAULT ''"),
            ("valid_to", "ALTER TABLE memories ADD COLUMN valid_to TEXT"),
            # The transaction axis. A row written before it has only one claim
            # about when it became known -- ``created_at`` -- so that is where
            # the window opens, and nothing closes it: the store never recorded
            # losing the belief, because it had nowhere to record it.
            (
                "known_from",
                "ALTER TABLE memories ADD COLUMN known_from TEXT NOT NULL DEFAULT ''",
            ),
            ("known_to", "ALTER TABLE memories ADD COLUMN known_to TEXT"),
            ("writer", "ALTER TABLE memories ADD COLUMN writer TEXT NOT NULL DEFAULT ''"),
        ):
            if column not in cols:
                db.execute(ddl)
        # Backfill, not a default: the window opens where the row said it was
        # written. Also covers rows this migration itself just created.
        db.execute("UPDATE memories SET valid_from = created_at WHERE valid_from = ''")
        db.execute("UPDATE memories SET known_from = created_at WHERE known_from = ''")
        # The graveyard mirrors the memories rows it archives, so it carries the
        # same column: `_archive` writes a fixed column list and `restore`
        # inserts back by name, and an archive created before this column existed
        # has to accept both. Rows archived earlier keep an empty writer rather
        # than guessing one.
        grave_cols = {row[1] for row in db.execute("PRAGMA table_info(graveyard)")}
        if "writer" not in grave_cols:
            db.execute("ALTER TABLE graveyard ADD COLUMN writer TEXT NOT NULL DEFAULT ''")

    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> MemoryStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _reload(self) -> None:
        # ORDER BY rowid, not created_at: timestamps have second precision, so
        # everything written in the same second compares equal and SQLite is free
        # to return it in any order. rowid is the write order, which is the order
        # the caller meant.
        rows = self._db.execute(
            "SELECT id, session_id, role, content, created_at, tokens,"
            " kind, importance, entities, source_text, tags, superseded_by, refs,"
            " fingerprint, accesses, weight, valid_from, valid_to,"
            " known_from, known_to, writer"
            " FROM memories ORDER BY rowid"
        ).fetchall()
        self._by_session = {}
        self._session_text = {}
        self._term_df.clear()
        self._id_to_session = {}
        self._by_id = {}
        index_fn, query_fn = _cached_tokenizers()
        prepared: list[tuple[str, list[str]]] = []

        for (
            mid,
            sid,
            role,
            content,
            created,
            tokens,
            kind,
            importance,
            entities,
            source,
            tags,
            superseded,
            refs,
            fingerprint,
            accesses,
            weight,
            valid_from,
            valid_to,
            known_from,
            known_to,
            writer,
        ) in rows:
            mem = Memory(
                id=mid,
                session_id=sid,
                role=role,
                content=content,
                created_at=created,
                kind=kind,
                importance=importance,
                entities=tuple(entities.split()) if entities else (),
                source_text=source,
                tags=tuple(tags.split()) if tags else (),
                superseded_by=superseded,
                refs=tuple(refs.split()) if refs else (),
                fingerprint=fingerprint & ((1 << 64) - 1),
                accesses=accesses,
                weight=weight,
                valid_from=valid_from or created,
                valid_to=valid_to or None,
                known_from=known_from or created,
                known_to=known_to or None,
                writer=writer or "",
            )
            self._by_session.setdefault(sid, []).append(mem)
            self._id_to_session[mid] = sid
            self._by_id[mid] = mem
            # Rows written before the tokens column existed get segmented once
            # here, then persisted on the next write of that row.
            prepared.append((mid, tokens.split() if tokens else index_fn(content)))

        # One lowered block per session, joined by newline so a term cannot match
        # across two turns by accident.
        for sid, turns in self._by_session.items():
            self._session_text[sid] = "\n".join(m.content.lower() for m in turns)

        self._index = BM25(
            k1=self._k1,
            b=self._b,
            index_fn=index_fn,
            query_fn=query_fn,
            fuzzy=True,
            # English inflections are folded on both sides: a question asking what
            # Melanie "camped" in has to match a memory saying she went
            # "camping". Applied here rather than in the stored token column so
            # an existing database needs no migration -- the persisted tokens
            # stay verbatim and are folded when the index is built.
            normalize=stem_term,
            phrase_bonus=PHRASE_BONUS,
            proximity_bonus=PROXIMITY_BONUS,
            proximity_window=PROXIMITY_WINDOW,
            proximity_min_terms=PROXIMITY_MIN_TERMS,
            proximity_min_doc_tokens=PROXIMITY_MIN_DOC_TOKENS,
        )
        self._index.index_tokens(prepared)
        self._data_version = self._db.execute("PRAGMA data_version").fetchone()[0]
        self._dirty = False

    def _ensure_fresh(self) -> None:
        """Rebuild the index if anything changed since the last read.

        Two sources of change, and the second was missing: this instance's own
        deferred writes, and writes made by *another* MemoryStore on the same
        file. PRAGMA data_version increments only when a different connection
        commits, which is exactly the signal needed -- an instance that never
        writes would otherwise serve a stale index forever while a sibling
        process updated the store.

        Rebuilding on every write made importing n turns cost O(n^2); deferring
        to the next read makes it O(n) once.
        """
        if self._dirty:
            self._reload()
            return
        version = self._db.execute("PRAGMA data_version").fetchone()[0]
        if version != self._data_version:
            self._reload()

    def _ensure_chain_fresh(self) -> None:
        """Refresh ``_by_id`` for chain walking, without rebuilding the index.

        ``supersede`` and ``unsupersede`` read ``_by_id`` to reject cycles and
        to find the row they are linking, but they never consult the BM25
        index. Calling ``_ensure_fresh`` there made every link pay a full
        rebuild on entry -- 49 rebuilds for 50 links, measured -- and the cost
        of that rebuild grows with the corpus, so a run of corrections was
        quadratic in a number it does not use.

        Every local write updates ``_by_id`` in place (``add`` appends, the two
        link methods patch the row they touched), so the only staleness this
        process cannot track itself comes from *another* connection committing.
        ``PRAGMA data_version`` moves exactly then, which is the one signal
        worth a rebuild.
        """
        version = self._db.execute("PRAGMA data_version").fetchone()[0]
        if version != self._data_version:
            self._reload()

    def _patch(self, mem: Memory) -> Memory:
        """Replace one row in both views at once, and return the new object.

        ``_by_id`` and ``_by_session`` are built from the same ``Memory``
        instance (``_reload`` and ``add`` both assign one object to both maps),
        so a row has exactly one correct value at any instant. A frozen dataclass
        cannot be amended, so every change replaces the object -- and every
        change has to replace it in *both* maps.

        Replacing only ``_by_id`` split them: the object in ``_by_session`` kept
        the old fields forever, because ``reinforce`` never marks the index
        dirty (no token changed) and ``session()`` is a read of the session view.
        The CLI printed "now ends at None" straight after ``supersede`` had
        closed a window -- the database and the ranking were right, the second
        map was stale. Concretely: D-048.

        A linear index lookup is cheap here because the id is already at hand;
        no caller patches more than one row per operation.
        """
        self._by_id[mem.id] = mem
        sid = mem.session_id
        turns = self._by_session.get(sid)
        if turns is not None:
            for i, old in enumerate(turns):
                if old.id == mem.id:
                    turns[i] = mem
                    break
        return mem

    # -- write -------------------------------------------------------------

    @staticmethod
    def new_session() -> str:
        return uuid.uuid4().hex[:12]

    def add(
        self,
        content: str,
        *,
        session_id: str | None = None,
        role: str = "user",
        timestamp: str | None = None,
        kind: str = "raw",
        importance: float = 0.5,
        entities: tuple[str, ...] | list[str] = (),
        source_text: str | None = None,
        index_source: bool = False,
        tags: tuple[str, ...] | list[str] = (),
        superseded_by: str | None = None,
        refs: tuple[str, ...] | list[str] = (),
        index_text: str | None = None,
        valid_from: str | None = None,
        known_from: str | None = None,
        writer: str = "",
    ) -> str:
        """Store one turn. Returns its id.

        A turn with no content is rejected rather than stored: an empty string
        would enter the index, match nothing, and inflate the apparent number of
        memories without ever being retrievable.

        ``index_text`` replaces the text that goes into the matching index, while
        ``content`` remains what is stored and returned. This exists because a
        long, explanatory document and a question rarely share their important
        words: the explanation contains every ordinary word of its domain, and
        BM25 rewards those crowded matches over the one distinctive name. Measured
        on PrecisionMemBench: indexing the full belief text scores 0.6104;
        indexing only its canonical name and aliases scores 0.7922. Keep it None
        to index what you store.

        ``tags`` are labels the caller supplies -- scope, domain, whatever the
        caller knows and the text does not say. Retrieval can filter on them, and
        that filter is the only way a text index learns to withhold something that
        is textually similar but contextually wrong. Tags must not contain spaces.

        ``superseded_by`` links this memory to the one that replaces it. Prefer
        ``supersede()``, which keeps both ends consistent.

        ``valid_from`` is when the fact became true, which is often not when it
        was recorded: backdating a note about last quarter is the normal case.
        Omitted, the window opens at ``timestamp`` -- or at now. Both go through
        the same normalisation, so a bare ``2026-01-15`` becomes midnight UTC
        and compares correctly against every other window.
        """
        text = content.strip()
        if not text:
            raise ValueError("empty content")
        if len(text) > MAX_CONTENT_CHARS:
            raise ValueError(
                f"content too long: {len(text)} chars (max {MAX_CONTENT_CHARS}); "
                "split it into turns rather than storing a document"
            )

        mid = uuid.uuid4().hex
        sid = session_id or self.new_session()
        # Normalised even when supplied: a stored timestamp is compared as a string
        # against other windows, and a caller writing a bare date would otherwise
        # sort before every instant of that same day.
        ts = _instant(timestamp) if timestamp else _now()
        since = _instant(valid_from) if valid_from else ts
        # The transaction axis opens where the store learned it, which by
        # default is when it was written. A backdated correction has a different
        # answer on purpose: the fact started being true in January, the store
        # started believing it in August.
        learned = _instant(known_from) if known_from else ts
        index_fn, _ = _cached_tokenizers()
        # index_source keeps the original turn in the matching index as well as
        # in source_text. A distilled memory is easier to read but can wash out
        # the words the question used; indexing both gives the query two ways in.
        base = index_text if index_text is not None else text
        indexed = f"{base} {source_text}" if index_source and source_text else base
        tok_list = index_fn(indexed)
        tokens = " ".join(tok_list)
        tag_text = " ".join(t.strip() for t in tags if t.strip())
        for t in tags:
            if " " in t.strip():
                raise ValueError(f"tag must not contain spaces: {t!r}")

        # Fingerprint the stored text, not the index text. Two memories that say
        # the same thing should collide even if one is indexed more narrowly.
        #
        # SimHash is a 64-bit *unsigned* value and SQLite's INTEGER is signed, so
        # anything with the top bit set overflows on insert. Store it as a two's
        # complement signed value and mask it back on read; the fingerprint itself
        # is unchanged.
        fp = simhash_of(text)
        fp_signed = fp - (1 << 64) if fp >= 1 << 63 else fp
        clamped_importance = max(0.0, min(1.0, importance))
        # The calling agent's identity. Stripped but not space-checked: agent
        # names contain a space (SpikeBot 007(OpenDesign-LOCAL)), which the tag
        # form forbids but a plain text column does not.
        writer_text = (writer or "").strip()

        sql = (
            "INSERT INTO memories"
            " (id, session_id, role, content, created_at, tokens,"
            " kind, importance, entities, source_text, tags, superseded_by, refs,"
            " fingerprint, accesses, weight, valid_from, valid_to,"
            " known_from, known_to, writer)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
        )
        params = (
            mid,
            sid,
            role,
            text,
            ts,
            tokens,
            kind,
            max(0.0, min(1.0, importance)),
            " ".join(entities),
            source_text,
            tag_text,
            superseded_by,
            " ".join(refs),
            fp_signed,
            0,
            clamped_importance,
            since,
            None,
            learned,
            None,
            writer_text,
        )
        if self._defer_commit:
            # Inside batch(): defer the fsync. A thousand individual commits is
            # most of the cost of a thousand writes.
            self._db.execute(sql, params)
        else:
            with self._db:
                self._db.execute(sql, params)

        mem = Memory(
            id=mid,
            session_id=sid,
            role=role,
            content=text,
            created_at=ts,
            kind=kind,
            importance=clamped_importance,
            entities=tuple(entities),
            source_text=source_text,
            tags=tuple(t.strip() for t in tags if t.strip()),
            superseded_by=superseded_by,
            refs=tuple(refs),
            fingerprint=fp,
            accesses=0,
            weight=clamped_importance,
            valid_from=since,
            valid_to=None,
            known_from=learned,
            known_to=None,
            writer=writer_text,
        )
        self._by_session.setdefault(sid, []).append(mem)
        self._id_to_session[mid] = sid
        self._by_id[mid] = mem
        prev = self._session_text.get(sid)
        self._session_text[sid] = text.lower() if prev is None else f"{prev}\n{text.lower()}"
        self._term_df.clear()
        # Incremental when possible: the index is extended with this row rather
        # than marked dirty, so the next search does not re-read the corpus.
        # Measured on a 2,930-row copy with a 10-token row: add 3.4 ms, and the
        # query that used to follow it with a full rebuild 408.1 ms -- of which
        # 299.2 ms walked the corpus re-counting terms that were already counted.
        # The incremental query answers in 16.3 ms.
        #
        # Two cases still fall back to the dirty flag. An already-dirty index
        # cannot be extended in place, because it does not yet contain the rows
        # written before this one. And a duplicate id would be refused by the
        # index itself.
        #
        # batch() used to be a third case, on the reasoning that one rebuild at
        # the end is what a batch is for. That reasoning was arithmetic about
        # fsync, not about the index: the appended rows are already in memory,
        # so rebuilding them at the end repeats work the writes had done. The
        # corpus-wide tables still have to be derived once, which is what
        # ``BM25._touch_stats`` defers to the next query -- measured on the same
        # copy, 50 writes inside a batch cost 37.7 ms whether or not the rows
        # are appended in place; what changes is the query after them, 393.0 ms
        # down to 16.7 ms.
        #
        # The token list handed to the index matches what _reload() would build
        # from the stored column, including its fallback to ``content`` when the
        # index-side tokeniser returned nothing.
        if not self._dirty:
            doc_tokens = tok_list if tok_list else index_fn(content)
            if not self._index.add_document(mid, doc_tokens):
                self._dirty = True
        return mid

    def _resolve_extractor(self) -> Extractor | None:
        """Look up the extractor once, from the environment.

        Deferred rather than done in __init__ so constructing a store never
        touches the ambient configuration. A caller that wants the model-free
        path gets it by simply never calling remember().
        """
        if not self._extractor_resolved:
            self._extractor = Extractor.from_env()
            self._extractor_resolved = True
        return self._extractor

    def remember_exchange(
        self,
        user: str,
        assistant: str,
        *,
        session_id: str | None = None,
        extractor: Extractor | None = None,
        index_source: bool = False,
        tags: tuple[str, ...] | list[str] = (),
        writer: str = "",
    ) -> list[str]:
        """Distil a question and its answer together.

        Preferred over ``remember(assistant)``: the question holds the vocabulary
        a future search will use. Extracting answers alone was measured to drop
        hit@1 from 0.925 to 0.475, because 63 of 127 turns -- almost every
        question -- were judged "nothing durable" and thrown away (D-023).
        """
        question = user.strip()
        answer = assistant.strip()
        if not answer:
            raise ValueError("empty answer")

        ext = extractor if extractor is not None else self._resolve_extractor()
        if ext is None:
            sid = session_id or self.new_session()
            return [
                self.add(question, session_id=sid, role="user", writer=writer),
                self.add(answer, session_id=sid, role="assistant", writer=writer),
            ]

        result = ext.extract(answer, question=question)
        if not result.ok:
            sid = session_id or self.new_session()
            return [
                self.add(question, session_id=sid, role="user", writer=writer),
                self.add(answer, session_id=sid, role="assistant", writer=writer),
            ]
        if not result.memories:
            return []

        sid = session_id or self.new_session()
        out: list[str] = []
        for memory in result.memories:
            out.append(
                self.add(
                    memory.content,
                    session_id=sid,
                    role="exchange",
                    kind=memory.kind,
                    importance=memory.importance,
                    entities=memory.entities,
                    source_text=f"Q: {question}\nA: {answer}",
                    index_source=index_source,
                    tags=tags,
                    writer=writer,
                )
            )
        return out

    def remember(
        self,
        content: str,
        *,
        session_id: str | None = None,
        role: str = "user",
        extractor: Extractor | None = None,
        tags: tuple[str, ...] | list[str] = (),
        valid_from: str | None = None,
        known_from: str | None = None,
        writer: str = "",
    ) -> list[str]:
        """Store a turn by distilling it into durable memories.

        Three outcomes, and the difference is the point:

        - the extractor produced memories -> those are stored, each with the
          original turn kept as ``source_text``
        - the extractor ran and found nothing durable -> **nothing is stored**;
          acknowledgements and restatements should not occupy the index
        - the extractor failed or is not configured -> the raw turn is stored,
          so an outage degrades quality rather than losing data

        Returns the ids written, which may be empty.
        """
        text = content.strip()
        if not text:
            raise ValueError("empty content")

        ext = extractor if extractor is not None else self._resolve_extractor()
        if ext is None:
            return [
                self.add(
                    text,
                    session_id=session_id,
                    role=role,
                    tags=tags,
                    valid_from=valid_from,
                    known_from=known_from,
                    writer=writer,
                )
            ]

        result = ext.extract(text)
        if not result.ok:
            return [
                self.add(
                    text,
                    session_id=session_id,
                    role=role,
                    tags=tags,
                    valid_from=valid_from,
                    known_from=known_from,
                    writer=writer,
                )
            ]
        if not result.memories:
            return []

        sid = session_id or self.new_session()
        ids: list[str] = []
        for memory in result.memories:
            ids.append(
                self.add(
                    memory.content,
                    session_id=sid,
                    role=role,
                    kind=memory.kind,
                    importance=memory.importance,
                    entities=memory.entities,
                    source_text=text,
                    tags=tags,
                    valid_from=valid_from,
                    known_from=known_from,
                    writer=writer,
                )
            )
        return ids

    @contextmanager
    def batch(self) -> Iterator[MemoryStore]:
        """Accumulate writes, commit once on exit.

        Importing 1,016 turns one commit at a time took 3.9 s; the same import
        inside a batch is bounded by tokenisation instead of by fsync.

            with store.batch():
                for turn in turns:
                    store.add(turn.text, session_id=turn.sid)
        """
        self._defer_depth += 1
        try:
            yield self
        except BaseException:
            self._defer_depth -= 1
            if self._defer_depth == 0:
                # A half-written batch is worse than none: roll back and rebuild
                # the in-memory state so it matches the database again.
                self._db.rollback()
                self._reload()
            raise
        else:
            self._defer_depth -= 1
            if self._defer_depth == 0:
                self._db.commit()

    def add_exchange(
        self,
        *,
        user: str,
        assistant: str,
        session_id: str | None = None,
        timestamp: str | None = None,
        writer: str = "",
    ) -> str:
        """Store a user/assistant pair as one session. Returns the session id."""
        sid = session_id or self.new_session()
        ts = timestamp or _now()
        self.add(user, session_id=sid, role="user", timestamp=ts, writer=writer)
        self.add(assistant, session_id=sid, role="assistant", timestamp=ts, writer=writer)
        return sid

    def reinforce(self, memory_id: str, *, delta: float = REINFORCE_DELTA) -> float | None:
        """Raise a memory's weight a little. Returns the new weight, or None.

        This is what `accesses` is for. Counting retrievals without letting them
        affect anything is bookkeeping; reinforcement is the point of the count,
        and pruning is the point of the weight.

        Capped at 1.0. A memory retrieved a thousand times is not ten times more
        relevant than one retrieved a hundred times, and unbounded growth would
        make the number impossible to interpret later.
        """
        self._ensure_fresh()
        mem = self._by_id.get(memory_id)
        if mem is None:
            return None
        new_weight = min(1.0, mem.weight + delta)
        with self._db:
            self._db.execute("UPDATE memories SET weight = ? WHERE id = ?", (new_weight, memory_id))
        self._patch(dc_replace(mem, weight=new_weight))
        return new_weight

    def decay(
        self, *, factor: float = 0.95, floor: float = 0.0, protect_accessed: bool = True
    ) -> int:
        """Multiply weights by ``factor``. Returns how many rows changed.

        Explicit, not time-based. A time-based decay has to decide what "age"
        means for a memory written once and read fifty times, and nothing here
        measures which answer is right. An explicit pass the caller schedules is
        honest about not knowing: run it weekly, after a sprint, or never.

        ``floor`` clamps the result so repeated passes cannot drive the whole
        corpus to zero and leave nothing worth keeping.

        ``protect_accessed`` skips memories that a search has returned at least
        once. This is the fix for a measured footgun, not a preference: with
        uniform decay and the shipped defaults, 45 passes take a never-retrieved
        row from 0.5 to 0.0497 -- below the default prune floor of 0.05 -- and 47
        passes take a row *retrieved once* to 0.0476, also below it. A store whose
        rows all sit at the default weight (because ``reinforce`` had no caller)
        therefore loses everything at 45 passes and nothing at 44. Skipping rows
        with ``accesses > 0`` breaks that cliff: the memory that was actually used
        keeps its weight and never reaches the floor, so decay only has to
        separate used from unused, which is the one distinction it can support.
        Pass ``False`` to restore the old uniform behaviour.

        A row protected here is not immune to ``prune(keep_sessions=N)``, which
        forgets by write order and does not consult weight.
        """
        if not 0.0 < factor <= 1.0:
            raise ValueError(f"factor must be in (0, 1], got {factor}")
        self._ensure_fresh()
        changed = 0
        accesses = self._accesses() if protect_accessed else {}
        with self._db:
            for mid, mem in self._by_id.items():
                if protect_accessed and accesses.get(mid, 0) > 0:
                    continue
                new_weight = max(floor, mem.weight * factor)
                if new_weight != mem.weight:
                    self._db.execute(
                        "UPDATE memories SET weight = ? WHERE id = ?", (new_weight, mid)
                    )
                    changed += 1
        if changed:
            self._refresh_weights()
        return changed

    def _accesses(self) -> dict[str, int]:
        """Access counts straight from the database, not the cached objects.

        ``_annotate`` writes the count to SQLite and deliberately leaves the
        in-memory copy stale (see its docstring), so ``_by_id`` cannot answer
        this question after the first search of a process.
        """
        rows = self._db.execute("SELECT id, accesses FROM memories").fetchall()
        return {mid: int(acc or 0) for mid, acc in rows}

    def _refresh_weights(self) -> None:
        """Re-read weights into memory without rebuilding the search index.

        A weight change touches no token, so the index is still valid; only the
        cached Memory objects need the new number.
        """
        rows = self._db.execute("SELECT id, weight FROM memories").fetchall()
        for mid, weight in rows:
            mem = self._by_id.get(mid)
            if mem is not None and mem.weight != weight:
                self._patch(dc_replace(mem, weight=weight))

    def prune(self, *, keep_sessions: int) -> int:
        """Delete the oldest sessions until at most `keep_sessions` remain.

        Forgetting is part of the design, not an apology: a memory store that only
        grows degrades, because every old near-duplicate competes with the answer
        (D-020). Retention is by write order, on the assumption that a user's
        recent work is what they ask about 閳?a heuristic, and the simplest one
        that does not require scoring memories.

        Deleted rows are copied to ``graveyard`` first, so ``restore`` can bring
        them back. Returns the number of sessions removed.
        """
        if keep_sessions < 1:
            raise ValueError("keep_sessions must be at least 1")
        if len(self._by_session) <= keep_sessions:
            return 0

        # Order sessions by their newest turn. rowid is write order and survives
        # same-second timestamps, which created_at does not.
        rows = self._db.execute(
            "SELECT session_id, MAX(rowid) AS last FROM memories GROUP BY session_id"
            " ORDER BY last DESC"
        ).fetchall()
        drop = [sid for sid, _ in rows[keep_sessions:]]

        with self._db:
            self._archive(
                "SELECT * FROM memories WHERE session_id = ?",
                [(s,) for s in drop],
                reason="prune",
            )
            self._db.executemany("DELETE FROM memories WHERE session_id = ?", [(s,) for s in drop])
        self._reload()
        return len(drop)

    def prune_by_weight(
        self, *, floor: float = 0.05, dry_run: bool = False, max_fraction: float = 0.5
    ) -> int:
        """Delete memories whose weight has fallen below ``floor``.

        The counterpart to ``decay``. ``prune(keep_sessions=N)`` forgets by write
        order, which D-022 measured as useless on a noisy corpus: it needs to
        delete 95% of everything before retrieval recovers, which is emptying
        rather than forgetting. This forgets by evidence instead -- a memory that
        was never retrieved and has decayed repeatedly is the one worth dropping,
        and one that keeps being retrieved never reaches the floor.

        ``dry_run`` reports the count without deleting. Deleting frees the index
        and is the kind of operation that should be looked at once before it runs.
        It is not final: the rows are archived first, so ``restore`` can undo it
        (D-060).

        ``max_fraction`` refuses a deletion that would take more than this share
        of the store, and is the second half of the same measured guard: a store
        at uniform weight used to go from 0 deleted at 44 decay passes to *all*
        deleted at 45, because every row fell below the floor at once. Refusing
        the bulk case turns that from "silent total loss" into an error the
        caller has to acknowledge. Raise it (up to 1.0) when deleting most of the
        store is genuinely what you want. A ``dry_run`` never raises: reporting
        that the next run would wipe the store is exactly what it is for.

        The guard stands down below ``MIN_ROWS_FOR_GUARD`` rows, where the one
        legitimate deletion is always a large fraction of a tiny store.

        Returns the number of memories (not sessions) removed or that would be.
        """
        self._ensure_fresh()
        victims = [mid for mid, mem in self._by_id.items() if mem.weight < floor]
        total = len(self._by_id)
        if dry_run or not victims:
            return len(victims)
        if total >= MIN_ROWS_FOR_GUARD and len(victims) > max_fraction * total:
            raise ValueError(
                f"refusing to delete {len(victims)} of {total} memories "
                f"({len(victims) / total:.0%}), above max_fraction={max_fraction:.0%}; "
                "decay with protect_accessed=True only drops never-retrieved rows, so "
                "a set this large means the floor is wrong for this store. Run with "
                "dry_run to see the count, or pass max_fraction=1.0 to override"
            )
        with self._db:
            self._archive(
                "SELECT * FROM memories WHERE id = ?",
                [(m,) for m in victims],
                reason="prune_by_weight",
            )
            self._db.executemany("DELETE FROM memories WHERE id = ?", [(m,) for m in victims])
        self._reload()
        return len(victims)

    def forget_session(self, session_id: str) -> int:
        """Delete a session. Returns how many turns were removed.

        The rows are archived first; ``restore`` can bring the session back.
        """
        with self._db:
            self._archive(
                "SELECT * FROM memories WHERE session_id = ?",
                [(session_id,)],
                reason="forget_session",
            )
            cur = self._db.execute("DELETE FROM memories WHERE session_id = ?", (session_id,))
        removed = cur.rowcount or 0
        if removed:
            self._reload()
        return removed

    # -- graveyard ---------------------------------------------------------

    def _archive(
        self,
        select_sql: str,
        params: list[tuple[str, ...]],
        *,
        reason: str,
    ) -> int:
        """Copy rows matching ``select_sql`` into ``graveyard``.

        Called inside the same transaction as the DELETE it precedes, so a crash
        cannot land between them. ``INSERT OR REPLACE`` because a restored memory
        that is deleted again should keep one graveyard row, the latest.

        Rows are inserted in the source table's global write order (its `rowid`),
        not in the order of ``params``. ``seq`` is AUTOINCREMENT, so insertion
        order becomes recency, and ``grave`` breaks same-second ties on it -- one
        delete batch stamps every tombstone with the same timestamp. Measured
        failure of the naive version: ``prune`` passes its sessions newest-first,
        so tombstones came out oldest-first within the batch and ``grave``
        reported the oldest deletion as the newest.
        """
        selected_all: list[tuple[int, tuple[str, ...]]] = []
        for param in params:
            rowids = [
                r[0]
                for r in self._db.execute(
                    select_sql.replace("SELECT *", "SELECT rowid", 1), param
                ).fetchall()
            ]
            batch = self._db.execute(select_sql, param).fetchall()
            if len(rowids) == len(batch):
                selected_all.extend(zip(rowids, batch, strict=True))
            else:
                # Should not happen; fall back to caller order rather than lose
                # rows, and let the transaction still commit.
                selected_all.extend((i, row) for i, row in enumerate(batch))
        if not selected_all:
            return 0
        selected_all.sort(key=lambda pair: pair[0])
        rows = [row for _, row in selected_all]
        now = datetime.now(UTC).isoformat(timespec="seconds")
        self._db.executemany(
            "INSERT OR REPLACE INTO graveyard"
            " (id, session_id, role, content, created_at, tokens,"
            " kind, importance, entities, source_text, tags, superseded_by, refs,"
            " fingerprint, accesses, weight, valid_from, valid_to,"
            " known_from, known_to, writer, deleted_at, reason)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [(*row, now, reason) for row in rows],
        )
        self._enforce_graveyard_cap()
        return len(rows)

    def _enforce_graveyard_cap(self) -> int:
        """Expire the oldest tombstones once the archive passes GRAVEYARD_CAP.

        An archive that grows without bound is a second copy of the store with
        worse ergonomics: nothing reads it, and a user who prunes in a loop pays
        for it on disk forever. The ceiling is a fixed count because both
        size-derived formulas failed a measurement -- see GRAVEYARD_CAP.

        ``rowid`` breaks ties on ``deleted_at``: timestamps have second precision
        and one prune writes every tombstone in the same second, so ordering by
        the timestamp alone is arbitrary (the same reason ``_reload`` orders by
        rowid).

        Returns how many rows were dropped.
        """
        held = self._db.execute("SELECT COUNT(*) FROM graveyard").fetchone()[0]
        excess = held - GRAVEYARD_CAP
        if excess <= 0:
            return 0
        self._db.execute(
            "DELETE FROM graveyard WHERE seq IN ("
            " SELECT seq FROM graveyard ORDER BY deleted_at ASC, seq ASC LIMIT ?)",
            (excess,),
        )
        return excess

    def grave(self, *, limit: int = 50) -> list[dict[str, str]]:
        """What has been deleted, newest first, without restoring anything.

        Answers "what did that prune actually take" after the fact. Reads the
        graveyard table directly; nothing here touches the index.
        """
        if limit < 1:
            raise ValueError("limit must be at least 1")
        rows = self._db.execute(
            "SELECT id, session_id, role, content, deleted_at, reason,"
            " weight, accesses, writer FROM graveyard"
            " ORDER BY deleted_at DESC, seq DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [
            {
                "id": r[0],
                "session_id": r[1],
                "role": r[2],
                "content": r[3],
                "deleted_at": r[4],
                "reason": r[5],
                "weight": r[6],
                "accesses": r[7],
                "writer": r[8],
            }
            for r in rows
        ]

    def graveyard_size(self) -> int:
        return self._db.execute("SELECT COUNT(*) FROM graveyard").fetchone()[0]

    def compaction_hint(self) -> dict[str, object] | None:
        """Say whether compaction would be worth it, or ``None`` if not.

        The signal is SQLite's freelist -- pages the file reserves but no row
        uses. Measured: a store that has only ever been written to has
        ``freelist_count = 0``, while one pruned from 3000 rows to 50 had 853 of
        1072 pages free (79.6%, 3.49 MB). Free pages are the bytes `compact`
        gives back, so the ratio is the thing itself rather than a proxy.

        The WAL was the obvious candidate and it is the wrong one. Measured on a
        store that never had a row deleted: it reached 4,132,392 bytes of WAL
        after 500 writes and stayed there, because `wal_autocheckpoint` (1000
        pages) bounds it. A big WAL means "this store has been written to", not
        "this store has wasted space", and a hint built on it would fire on every
        healthy store.

        Both thresholds must be met: at least 30% of pages free *and* at least
        1 MB of them. Either alone misfires -- a 20-row store that deletes 8 is
        40% free and not worth a rewrite, and 500 KB of slack on a 200 MB store
        is noise.

        Returns ``None`` when compaction would not help, so a caller can write
        ``if hint := store.compaction_hint()`` without re-checking.
        """
        page_count = self._db.execute("PRAGMA page_count").fetchone()[0]
        free_pages = self._db.execute("PRAGMA freelist_count").fetchone()[0]
        page_size = self._db.execute("PRAGMA page_size").fetchone()[0]
        if page_count <= 0:
            return None
        free_bytes = free_pages * page_size
        free_ratio = free_pages / page_count
        if free_ratio < COMPACT_HINT_MIN_RATIO or free_bytes < COMPACT_HINT_MIN_BYTES:
            return None
        return {
            "free_bytes": free_bytes,
            "free_ratio": round(free_ratio, 3),
            "free_pages": free_pages,
            "page_count": page_count,
            "suggestion": (
                f"{free_bytes:,} bytes ({free_ratio:.0%} of the file) are free pages left "
                "by deletions. Run compact (CLI `compact --apply`, MCP b4a_compact "
                "with apply true) to return them to the filesystem."
            ),
        }

    def disk_bytes(self) -> dict[str, int]:
        """Bytes on disk, split so a report does not lie about WAL.

        SQLite in WAL mode is three files, and after a large prune the `-wal`
        dominates: measured 4,128,272 bytes of WAL against 245,760 of main file,
        because every delete is still sitting in the log. A "database size" that
        reads only the main file understates what the user pays for by 17x, so
        both the parts and the total are returned.
        """
        parts: dict[str, int] = {}
        for suffix, label in (("", "main"), ("-wal", "wal"), ("-shm", "shm")):
            p = Path(str(self.path) + suffix)
            parts[label] = p.stat().st_size if p.exists() else 0
        parts["total"] = parts["main"] + parts["wal"] + parts["shm"]
        return parts

    def compact(self, *, dry_run: bool = False) -> dict[str, int]:
        """Return free space to the filesystem after deletions.

        Deleting rows only marks pages reusable; the file never shrinks, and in
        WAL mode the deletes accumulate in the log instead. Measured on 300 rows
        pruned to 5: 4,415,040 bytes on disk, of which 4,128,272 were `-wal`.

        Two statements are needed and neither is sufficient alone:

        - `VACUUM` rewrites the database compactly, but on its own it changed the
          total by **zero** bytes -- everything still sat in the log;
        - `wal_checkpoint(TRUNCATE)` empties the log, but leaves the main file's
          free pages alone.

        Together they took the same store to 401,408 bytes, a 90.9% reduction.
        The checkpoint runs second on purpose: VACUUM writes to the log too, and
        checkpointing first leaves that new output behind (measured: 1,042,576
        bytes instead of 401,408).

        ``dry_run`` reports what the parts are now and changes nothing. Returns
        the same shape as ``disk_bytes`` with ``reclaimed`` added.

        Raises ``RuntimeError`` if a transaction is open: SQLite refuses to
        VACUUM inside one, and silently committing someone else's pending write
        to get around that would be worse than saying so.
        """
        before = self.disk_bytes()
        result = dict(before)
        result["reclaimed"] = 0
        if dry_run:
            return result

        if self._db.in_transaction:
            raise RuntimeError(
                "cannot compact inside a transaction: commit or roll back the pending "
                "write first, or compact from a store that is not mid-batch"
            )

        self._db.execute("VACUUM")
        self._db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        # VACUUM rewrites every row, so the page count and free list changed; the
        # in-memory index does not depend on either, but a stale `data_version`
        # would make the next read rebuild for no reason.
        self._data_version = self._db.execute("PRAGMA data_version").fetchone()[0]

        after = self.disk_bytes()
        result.update(after)
        result["reclaimed"] = before["total"] - after["total"]
        return result

    def restore(self, *, session_id: str | None = None, memory_id: str | None = None) -> int:
        """Put deleted memories back into the live table.

        Pass exactly one of ``session_id`` (every archived turn from that session)
        or ``memory_id``. The row is reinserted with its original id, timestamps,
        tags, weight and access count, so a restored memory is the same memory
        rather than a copy that has to earn its history again.

        A row that is already live is skipped instead of duplicated: restoring
        twice is not an error, it just does nothing the second time.

        Returns how many memories came back.
        """
        if (session_id is None) == (memory_id is None):
            raise ValueError("pass exactly one of session_id or memory_id")

        if memory_id is not None:
            rows = self._db.execute("SELECT * FROM graveyard WHERE id = ?", (memory_id,)).fetchall()
        else:
            rows = self._db.execute(
                "SELECT * FROM graveyard WHERE session_id = ? ORDER BY seq", (session_id,)
            ).fetchall()
        if not rows:
            return 0

        columns = [d[0] for d in self._db.execute("SELECT * FROM graveyard LIMIT 0").description]
        # ``seq`` is the graveyard's own ordering key, not a column of memories.
        keep = [i for i, name in enumerate(columns) if name not in ("deleted_at", "reason", "seq")]
        names = [columns[i] for i in keep]
        placeholders = ", ".join("?" for _ in keep)
        inserts = [tuple(row[i] for i in keep) for row in rows]

        # ``rows`` holds full graveyard tuples, so the selector must be read from
        # its declared column index -- row[0] is ``seq``, not ``id`` since the
        # archive gained an ordering key.
        seq_at = columns.index("seq")
        with self._db:
            self._db.executemany(
                f"INSERT OR IGNORE INTO memories ({', '.join(names)}) VALUES ({placeholders})",
                inserts,
            )
            self._db.executemany(
                "DELETE FROM graveyard WHERE seq = ?", [(row[seq_at],) for row in rows]
            )
        self._reload()
        return len(inserts)

    # -- read --------------------------------------------------------------

    def __len__(self) -> int:
        return sum(len(v) for v in self._by_session.values())

    @property
    def sessions(self) -> int:
        return len(self._by_session)

    def stats(self) -> dict[str, int]:
        self._ensure_fresh()
        return {
            "turns": len(self),
            "sessions": self.sessions,
            "index_terms": len(self._index._df),
            # Reported because a store whose only visible counts are live rows
            # looks empty after a prune while hundreds of archived rows still
            # hold disk. `grave` shows what they are (D-060).
            "graveyard": self.graveyard_size(),
        }

    def writer_counts(self) -> dict[str, int]:
        """Live memories per writer, most prolific first.

        The writer column is metadata, not indexed, so this is a plain scan
        over ``_by_id``. An empty writer is its own key: rows written before
        the column existed, and callers that did not name themselves, are
        indistinguishable and both count there rather than being invented into
        a name.
        """
        self._ensure_fresh()
        counts: dict[str, int] = {}
        for mem in self._by_id.values():
            counts[mem.writer] = counts.get(mem.writer, 0) + 1
        return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        tags: Sequence[str] | None = None,
        kinds: Sequence[str] | None = None,
        writers: Sequence[str] | None = None,
        include_superseded: bool = False,
        expand_refs: bool = False,
        weight_blend: float = 0.0,
        as_of: str | None = None,
        known_as_of: str | None = None,
    ) -> SearchResult:
        """Retrieve sessions and report the checks that need no model.

        Returns evidence, not a verdict. Whether a session actually answers the
        question is the caller's call -- see docs/decisions.md D-011.

        The filters exist because text similarity alone cannot tell a memory
        that *should* be withheld from one that *should* be returned. ``tags`` keeps
        only memories carrying at least one of the given labels -- scope is caller
        knowledge, not something the words contain. ``kinds`` restricts to given
        kinds. ``writers`` keeps only memories written by one of the named
        agents (exact match on the ``writer`` column); memories with an empty
        writer never match a named one. Superseded memories are excluded unless
        ``include_superseded``.

        ``expand_refs`` appends the memories a hit points at. Off by default: it
        trades precision for completeness, and the caller is the only one who
        knows which they need right now.

        ``weight_blend`` mixes reinforcement weight into the ranking. 0.0 leaves
        BM25 untouched, which is the default and what every published number was
        measured with. 1.0 scales each score by the memory's weight relative to
        0.5. Intermediate values interpolate. It is opt-in because nothing here
        has measured that weight helps ranking -- only that pruning can use it.

        ``as_of`` asks the question as it stood at an instant, which is the
        defining behaviour of a bitemporal store and not something ranking can
        fake. On that path the window alone decides visibility -- a memory is
        visible when ``valid_from <= as_of < valid_to`` -- and
        ``include_superseded`` is ignored, because it describes *now* while
        ``as_of`` describes an era.

        ``known_as_of`` asks the other question: what did this store *believe* at
        an instant, regardless of whether the belief was true then. It filters on
        the transaction window -- ``known_from <= known_as_of < known_to`` -- and
        composes with ``as_of`` rather than replacing it: give both and the answer
        must have been both true and believed. A backdated correction is the case
        that needs the split: told in August about a change that happened in June,
        the store cannot answer "what did we believe in July" from the valid window
        alone -- it would say June's fact, which nobody had heard of yet.
        """
        if top_k < 1:
            raise ValueError(f"top_k must be at least 1, got {top_k}")
        self._ensure_fresh()

        at: datetime | None = None
        if as_of is not None:
            at = _as_dt(as_of)
            if at is None:
                raise ValueError(f"as_of is not an ISO instant: {as_of!r}")

        believed_at: datetime | None = None
        if known_as_of is not None:
            believed_at = _as_dt(known_as_of)
            if believed_at is None:
                raise ValueError(f"known_as_of is not an ISO instant: {known_as_of!r}")

        # Which memory each score actually belongs to, for the rows that were
        # redirected to a replacement. Empty on the unfiltered path, where no
        # redirect happens.
        score_sources: dict[str, str] = {}

        filtering = (
            tags is not None
            or kinds is not None
            or writers is not None
            or not include_superseded
            or expand_refs
            or at is not None
            or believed_at is not None
        )
        if filtering:
            # Filtering after a fixed top_k*3 window silently empties the result
            # whenever the filter rejects most of the window. Ranking the whole
            # matching set costs little at this corpus size and keeps the filter
            # truthful.
            #
            # The same question is handed to the ranker as a candidate predicate
            # (D-074): a memory this read can never return must not pay for a BM25
            # score or a proximity scan first. The answers are cached per memory,
            # so the kept rows are not resolved a second time by the loop below;
            # ``seen`` stays there, because two memories can redirect to one
            # replacement and only the first may keep the score.
            dated_read = at is not None or believed_at is not None
            resolved: dict[str, str | None] = {}

            def visible_target(mid: str) -> str | None:
                # A hit on a superseded memory is redirected to its replacement,
                # not dropped. Dropping was the first implementation and it lost
                # the answer entirely: "main store" matched the old MySQL memory,
                # the new PostgreSQL memory never says "main store", and the
                # search returned nothing at all. The score stays the old one's
                # because the old one is what matched.
                # With a date given, the window replaces the redirect: following
                # ``superseded_by`` would answer March with June's memory, which
                # is the failure ``as_of`` exists to prevent. The row that was
                # true in March is in this candidate set already. ``known_as_of``
                # has the same reason from the other side: the hit on the old
                # fact is the belief that was actually held, and redirecting it
                # to the replacement -- which the store had not yet been told
                # about at that instant -- would erase the very history asked for.
                if mid in resolved:
                    return resolved[mid]
                target = mid if dated_read else (mid if include_superseded else self._current(mid))
                if target is not None and not self._visible(
                    target, tags, kinds, include_superseded, at, believed_at, writers
                ):
                    target = None
                resolved[mid] = target
                return target

            raw = self._index.search(
                query,
                top_k=len(self._index),
                candidate_filter=lambda mid: visible_target(mid) is not None,
            )
            hits = []
            seen: set[str] = set()
            for mid, score in raw:
                target = visible_target(mid)
                if target is None or target in seen:
                    continue
                seen.add(target)
                hits.append((target, score))
                if target != mid:
                    # The score belongs to ``mid`` -- that row is what matched.
                    # Recorded here rather than inferred later because the fold
                    # step keeps only one hit per session and would lose it.
                    score_sources[target] = mid
        else:
            # Fold needs to see a session's other turns, so the candidate window
            # is wider than top_k: at top_k*3 a session's matching turns could
            # fall outside the window and the fold would never see them.
            hits = self._index.search(query, top_k=top_k * 10)

        hits = self._fold_sessions(hits)

        # A dated read describes an era, so the evidence maps have to be that
        # era's too -- otherwise coverage and missing_terms are computed against
        # memories the ranking just refused to return.
        #
        # corpus_missing is the exception, and it is passed separately: it
        # answers "does the store hold this word at all", which is a fact about
        # the whole corpus and not about any one instant. Folding the era in
        # there reported a future-dated memory as "the corpus has never contained
        # 娑撹绨? -- telling the caller the concept was unknown when the truth was
        # that it was unknown *then*. Same shape as the false refusals D-018
        # spent 27 abstentions to name, so the two questions get two inputs.
        if at is not None or believed_at is not None:
            by_session, session_text, id_to_session = self._era(at, believed_at)
            corpus_texts: list[str] | None = list(self._session_text.values())
            term_df_cache: dict[str, int] | None = None
        else:
            by_session, session_text, id_to_session = (
                self._by_session,
                self._session_text,
                self._id_to_session,
            )
            corpus_texts = None
            term_df_cache = self._term_df

        if expand_refs and hits:
            # Truncate to the requested number *first*, then expand: a relation's
            # participants are appended to the result, they do not compete with it
            # for one of the top_k slots. Expanding before truncating would let a
            # high-scoring relation push out everything else and then keep its
            # refs anyway.
            hits = self._with_refs(
                hits[:top_k], tags, kinds, include_superseded, at, believed_at, writers
            )
            return self._annotate(
                build_evidence(
                    query=query,
                    hits=hits,
                    by_session=by_session,
                    session_text=session_text,
                    id_to_session=id_to_session,
                    sessions_searched=self.sessions,
                    top_k=len(hits),
                    score_sources=score_sources,
                    corpus_texts=corpus_texts,
                    term_df_cache=term_df_cache,
                )
            )

        hits = self._blend_weights(hits, weight_blend)
        return self._annotate(
            build_evidence(
                query=query,
                hits=hits,
                by_session=by_session,
                session_text=session_text,
                id_to_session=id_to_session,
                sessions_searched=self.sessions,
                top_k=top_k,
                score_sources=score_sources,
                corpus_texts=corpus_texts,
                term_df_cache=term_df_cache,
            )
        )

    def duplicates_of(self, memory_id: str, *, threshold: int = DEFAULT_THRESHOLD) -> list[str]:
        """Memories that may be saying the same thing as ``memory_id``.

        A linear scan. At a few thousand memories that is well under a
        millisecond, and a SimHash bucket index would be the wrong first move --
        the point is to notice, not to scale.

        Superseded memories are excluded: a replacement resembling the thing it
        replaced is the intended outcome, not a duplicate.
        """
        self._ensure_fresh()
        mem = self._by_id.get(memory_id)
        if mem is None or not mem.fingerprint:
            return []
        # A replaced memory has no duplicates to report: it is not the current
        # statement of anything, and its resemblance to its own replacement is the
        # intended outcome rather than a duplicate to flag.
        if mem.superseded_by:
            return []
        out: list[str] = []
        for other in self._by_id.values():
            if other.id == memory_id or not other.fingerprint or other.superseded_by:
                continue
            if near_duplicate(mem.fingerprint, other.fingerprint, threshold):
                out.append(other.id)
        return out

    def duplicate_groups(self, *, min_size: int = 2) -> list[list[Memory]]:
        """Memories across the store that say the same thing verbatim.

        ``duplicates_of`` answers "what looks like this one memory"; this answers
        "what in the store is said more than once", which is the part of
        cross-session aggregation that needs no model. On the store this was
        measured against, grouping on normalised text covers 1013 of 2999 rows
        (33.8%) while SimHash near-duplicates cover 1049 -- the 36 extra rows are
        the entire difference, so the exact grouping is the useful shape and a
        similarity pass would mostly re-find what it already had.

        Grouping key is lowercased, whitespace-collapsed text, the same
        normalisation ``simhash.shingles`` uses. Deliberately not SimHash: a
        threshold tuned for paragraphs collides on the 80-character median memory
        (25,937 of 86,018 pairs at threshold 10 were Jaccard < 0.5).

        This **reports**; it never merges. Merging is irreversible, and deciding
        that two memories are one statement is the caller's call (D-028).
        Superseded memories are excluded, matching ``duplicates_of``: a replacement
        resembling what it replaced is the intended outcome, not a duplicate.

        Groups come back largest first, then by write order of their first member
        -- insertion order, not id, so the order is the same on every run.
        """
        self._ensure_fresh()
        buckets: dict[str, list[Memory]] = {}
        first_pos: dict[str, int] = {}
        # _by_id iterates in write order (rowid), which is what the tie-break needs.
        for pos, mem in enumerate(self._by_id.values()):
            if mem.superseded_by:
                continue
            key = " ".join(mem.content.lower().split())
            if not key:
                continue
            if key not in buckets:
                buckets[key] = []
                first_pos[key] = pos
            buckets[key].append(mem)
        groups = [
            (first_pos[k], members) for k, members in buckets.items() if len(members) >= min_size
        ]
        groups.sort(key=lambda item: (-len(item[1]), item[0]))
        return [members for _, members in groups]

    def _fold_sessions(self, hits: list[tuple[str, float]]) -> list[tuple[str, float]]:
        """Score a session from its best turn plus its next two.

        Max-only was the first implementation, and it undercounts a session whose
        question words landed in different turns. The Chinese temporal question
        is the worked example: 缁楊兛绔撮悧?matched one turn and 娑撳﹪妾?another, so no
        single turn outscored an unrelated session that happened to contain a
        question word. Folding moved that question from rank 4 to 1 and the
        benchmark from MRR 0.9404 to 0.9600.

        The best turn still dominates, so a weak turn can never lift a session on
        its own. Ties keep insertion order -- the same rule the index uses, and
        for the same reason: the same query must return the same answer run to
        run.
        """
        if not hits:
            return hits
        per_session: dict[str, list[float]] = {}
        representative: dict[str, str] = {}
        for memory_id, score in hits:
            sid = self._id_to_session.get(memory_id)
            if sid is None:
                continue
            per_session.setdefault(sid, []).append(score)
            representative.setdefault(sid, memory_id)
        folded: list[tuple[str, float]] = []
        for sid, scores in per_session.items():
            scores.sort(reverse=True)
            folded.append((representative[sid], scores[0] + SESSION_FOLD_BETA * sum(scores[1:3])))
        folded.sort(key=lambda kv: -kv[1])
        return folded

    def _blend_weights(
        self, hits: list[tuple[str, float]], weight_blend: float
    ) -> list[tuple[str, float]]:
        """Scale BM25 scores by reinforcement weight. No-op at 0.0.

        Weight 0.5 is neutral: a memory at the default weight keeps its score
        exactly. Below 0.5 shrinks, above 0.5 grows. That makes the parameter
        interpretable -- 0.5 is "do nothing" -- and means a corpus that never
        called reinforce() is unaffected even at blend 1.0.
        """
        if weight_blend <= 0.0:
            return hits
        out: list[tuple[str, float]] = []
        for mid, score in hits:
            mem = self._by_id.get(mid)
            if mem is None:
                out.append((mid, score))
                continue
            factor = 1.0 + weight_blend * (mem.weight / 0.5 - 1.0)
            out.append((mid, score * max(0.0, factor)))
        out.sort(key=lambda kv: -kv[1])
        return out

    def _annotate(self, result: SearchResult) -> SearchResult:
        """Attach duplicate hints and bump access counts.

        Access counts are written here rather than in a background pass because
        this is the only moment the store knows a memory was useful. The in-memory
        copy is left alone: updating it would mark the index dirty and rebuild on
        the next read, which costs far more than a stale counter on an object
        nothing ranks by yet.

        Reinforcement is gated on ``reinforce_on_search``, which defaults to
        False. Turning it on makes ``weight`` mean something -- a retrieved
        memory rises 0.03 per hit, and ``decay`` can then tell used from unused.
        Left off, `weight` stays at its default and weight-based pruning can only
        distinguish nothing. The flag is off by default because it changes write
        behaviour on the read path, and every published benchmark number was
        measured with it off.
        """
        if not result.evidence:
            return result

        # Duplicate detection is deliberately absent from this path. It is a
        # linear scan over the corpus -- 5 ms against 2893 memories, more than
        # half the cost of a query that otherwise takes 4 ms -- and it answers a
        # maintenance question, not a retrieval one. Callers that want it call
        # duplicates_of(id) directly; no MCP tool exposes it.
        enriched = list(result.evidence)

        # Credit the turn that matched, not the session's first turn. Evidence
        # carries `memory` = the first turn so a caller has something readable
        # to show, and an earlier version counted every retrieval against it:
        # a query matching only the second turn of a session incremented the
        # first turn and left the matching one at zero.
        ids = [((e.matched_memory_id or e.memory.id),) for e in result.evidence]
        with self._db:
            self._db.executemany("UPDATE memories SET accesses = accesses + 1 WHERE id = ?", ids)
            if self.reinforce_on_search:
                self._db.executemany(
                    "UPDATE memories SET weight = MIN(1.0, weight + ?) WHERE id = ?",
                    [(REINFORCE_DELTA, mid) for (mid,) in ids],
                )
        if self.reinforce_on_search:
            self._refresh_weights()
        return dc_replace(result, evidence=enriched)

    def _with_refs(
        self,
        hits: list[tuple[str, float]],
        tags: Sequence[str] | None,
        kinds: Sequence[str] | None,
        include_superseded: bool,
        as_of: datetime | None = None,
        known_as_of: datetime | None = None,
        writers: Sequence[str] | None = None,
    ) -> list[tuple[str, float]]:
        """Append referenced memories after the hits that point at them.

        The ref inherits the score of the memory that named it. It came in through
        that memory, not through its own match, and inventing a score for it would
        make it look independently retrieved.
        """
        seen = {mid for mid, _ in hits}
        out = list(hits)
        for mid, score in hits:
            mem = self._by_id.get(mid)
            if mem is None:
                continue
            for ref in mem.refs:
                if ref in seen:
                    continue
                if not self._visible(
                    ref, tags, kinds, include_superseded, as_of, known_as_of, writers
                ):
                    continue
                seen.add(ref)
                out.append((ref, score))
        return out

    def link(self, from_id: str, to_ids: Sequence[str]) -> int:
        """Point one memory at others. Returns how many links were accepted.

        Used for relations: a memory saying "auth depends on Redis" is far more
        useful if asking about it also surfaces the Redis memory. Unknown target
        ids are skipped rather than raising, because links are often built while
        the target is still being written and a missing one is not a bug -- but
        the count tells the caller what actually landed.
        """
        self._ensure_fresh()
        if from_id not in self._by_id:
            return 0
        current = list(self._by_id[from_id].refs)
        fresh = [t for t in to_ids if t != from_id and t in self._by_id and t not in current]
        if not fresh:
            return 0

        with self._db:
            self._db.execute(
                "UPDATE memories SET refs = ? WHERE id = ?",
                (" ".join(current + fresh), from_id),
            )
        # ``refs`` is not indexed, so the ranking is already right and this link
        # owes the search index nothing. It used to set ``_dirty = True`` anyway,
        # and ``link`` opens with ``_ensure_fresh`` -- so a run of links rebuilt
        # the whole index once per call (19/49/119 rebuilds for 19/49/119 links
        # on 20/50/120 memories). That was a pure cost bug: every read path
        # refreshes, so ``expand_refs`` was never stale, only slow.
        # Patching ``_by_id`` keeps it correct without the rebuild. It must go
        # through ``_patch``, not an assignment to ``_by_id``: ``_by_session``
        # holds the same object (D-048).
        self._patch(dc_replace(self._by_id[from_id], refs=tuple(current + fresh)))
        return len(fresh)

    def _current(self, memory_id: str, *, stop_at: str | None = None) -> str | None:
        """Follow the supersession chain to the memory that is current now.

        Returns None on a cycle or when reaching ``stop_at``. The latter checks
        a proposed link before writing it. A corrupt database should make a
        search return less, never hang.
        """
        seen: set[str] = set()
        mid = memory_id
        while True:
            if mid == stop_at or mid in seen:
                return None
            seen.add(mid)
            mem = self._by_id.get(mid)
            if mem is None:
                return None
            if not mem.superseded_by:
                return mid
            mid = mem.superseded_by

    def _visible(
        self,
        memory_id: str,
        tags: Sequence[str] | None,
        kinds: Sequence[str] | None,
        include_superseded: bool,
        as_of: datetime | None = None,
        known_as_of: datetime | None = None,
        writers: Sequence[str] | None = None,
    ) -> bool:
        mem = self._by_id.get(memory_id)
        if mem is None:
            return True
        if as_of is not None or known_as_of is not None:
            # A date decides visibility on its own. ``include_superseded`` asks
            # about *now*, and letting it widen a dated read to every era at
            # once would answer a March question with June's memory -- the exact
            # failure the window exists to prevent.
            #
            # With both axes given the answer must satisfy both: a memory the
            # store had not yet been told about is not something it believed, no
            # matter what the valid window says.
            if as_of is not None and not self._in_window(mem, as_of):
                return False
            if known_as_of is not None and not self._believed(mem, known_as_of):
                return False
        elif not include_superseded and mem.superseded_by:
            return False
        if kinds is not None and mem.kind not in kinds:
            return False
        # Writer filtering is exact, unlike tags: an unnamed memory (empty
        # writer) never matches a named writer, and a name matches only itself.
        if writers is not None and mem.writer not in writers:
            return False
        # An untagged memory has no scope, so no scope can exclude it. Only a
        # memory that *claims* a scope can be filtered out by one -- otherwise the
        # universal beliefs become invisible to every query that is not itself
        # universal, which is the opposite of universal.
        out_of_scope = tags is not None and mem.tags and not (set(tags) & set(mem.tags))
        return not out_of_scope

    @staticmethod
    def _in_window(mem: Memory, at: datetime) -> bool:
        """Is ``mem`` true at ``at``? Half-open: [valid_from, valid_to).

        Half-open because the instant of replacement belongs to the replacement:
        at the switch exactly one memory answers, not two.

        An unparseable timestamp counts as *visible*. A row holding
        ``yesterday-ish`` is corrupt, and dropping it would turn a formatting
        mistake into data loss -- the one failure worth paying precision for.
        Windows are compared as datetimes, not strings, so a hand-written
        timestamp with a different offset still lands in the right place.
        """
        opens = _as_dt(mem.valid_from) or _as_dt(mem.created_at)
        if opens is not None and at < opens:
            return False
        closes = _as_dt(mem.valid_to)
        return closes is None or at < closes

    @staticmethod
    def _believed(mem: Memory, at: datetime) -> bool:
        """Did this store hold ``mem`` as its belief at ``at``?

        The transaction axis, half-open: [known_from, known_to). Deliberately
        separate from ``_in_window`` because it answers a different question --
        when we learned it, not when it became true. A fact can be true for
        months before anyone writes it down, and a store that conflates the two
        cannot say when it started knowing something.

        ``known_from`` falls back to ``created_at`` for the same reason
        ``valid_from`` does: a row written before the column existed has only
        one claim about when it became known. A corrupt ``known_from`` counts as
        believed, matching ``_in_window``'s refusal to turn a formatting
        mistake into data loss.
        """
        opens = _as_dt(mem.known_from) or _as_dt(mem.created_at)
        if opens is not None and at < opens:
            return False
        closes = _as_dt(mem.known_to)
        return closes is None or at < closes

    def _era(
        self, at: datetime | None, believed_at: datetime | None = None
    ) -> tuple[dict[str, list[Memory]], dict[str, str], dict[str, str]]:
        """The store as it stood at ``at``: same three maps, filtered by window.

        Needed because presence checks read `session_text` and coverage reads it
        too. Leaving the whole corpus in place would report a March question as
        fully covered by a memory that only exists in June -- the evidence would
        deny what the ranking had just got right.

        ``sessions_searched`` deliberately stays the whole store's count: a
        session that exists but says nothing yet was searched, and claiming
        otherwise would make an empty result look like a missing session.

        Either axis may be omitted (``None``), in which case it does not filter:
        ``as_of`` alone asks what was true, ``known_as_of`` alone asks what was
        believed, and both together ask the intersection.
        """
        by_session: dict[str, list[Memory]] = {}
        session_text: dict[str, str] = {}
        id_to_session: dict[str, str] = {}
        for sid, turns in self._by_session.items():
            live = [
                m
                for m in turns
                if (at is None or self._in_window(m, at))
                and (believed_at is None or self._believed(m, believed_at))
            ]
            if not live:
                continue
            by_session[sid] = live
            session_text[sid] = "\n".join(m.content.lower() for m in live)
            for mem in live:
                id_to_session[mem.id] = sid
        return by_session, session_text, id_to_session

    def memory(self, memory_id: str) -> Memory | None:
        """One memory by id, or None. Triggers a reload if the store changed.

        Access counts are read from the database here rather than trusted from the
        in-memory copy. `_annotate` bumps them on every search but deliberately
        does not rebuild the index to reflect that, so the cached object lags by
        exactly the reads that just happened -- which makes a counter look broken
        the moment anyone checks it.
        """
        self._ensure_fresh()
        mem = self._by_id.get(memory_id)
        if mem is None:
            return None
        row = self._db.execute(
            "SELECT accesses FROM memories WHERE id = ?", (memory_id,)
        ).fetchone()
        if row is not None and row[0] != mem.accesses:
            return dc_replace(mem, accesses=row[0])
        return mem

    def supersede(
        self, old_id: str, new_id: str, *, valid_to: str | None = None, known_to: str | None = None
    ) -> bool:
        """Mark ``old_id`` as replaced by ``new_id``, and close its window.

        Returns False when either id is unknown, rather than raising: a caller
        tidying up after a crash should not have to distinguish "already gone"
        from "never existed". The pair is checked so a typo cannot orphan a
        memory by pointing at nothing.

        The old window ends where the replacement's begins, not at ``now()``.
        A backdated correction would otherwise leave the old fact standing for
        every instant between when it stopped being true and when somebody got
        around to recording the change. Pass ``valid_to`` when the two really do
        differ, which they do when a change was decided before it was announced.

        The transaction axis closes separately and defaults to the replacement's
        ``known_from``: the old belief stops being held exactly when the new one
        starts. That is usually ``now()`` -- later than ``valid_to`` -- because
        hearing about a change is a separate event from the change itself.
        """
        self._ensure_chain_fresh()
        if old_id not in self._by_id or new_id not in self._by_id:
            return False
        if old_id == new_id:
            raise ValueError("a memory cannot supersede itself")
        if self._current(new_id, stop_at=old_id) is None:
            raise ValueError("supersession must not create or extend a cycle")

        old_mem = self._by_id.get(old_id)
        new_mem = self._by_id.get(new_id)
        if valid_to is None:
            closes_at = new_mem.valid_from if new_mem is not None else _now()
        else:
            closes_at = _instant(valid_to)
        # The belief ended when the replacement was recorded, which is the
        # replacement's own ``known_from`` -- not its ``valid_from``. A store told
        # in August about a change that happened in June kept trusting the old
        # fact until August.
        if known_to is None:
            believed_until = new_mem.known_from if new_mem is not None else _now()
        else:
            believed_until = _instant(known_to)
        # A window that ends before it starts describes nothing, and would make
        # the memory invisible under every ``as_of`` including its own era. The
        # transaction axis has the same failure mode and needs the same guard: a
        # replacement recorded before the fact it replaces was recorded yields an
        # empty belief window, so the old belief answers no ``known_as_of`` at
        # all -- not even the instant it was actually held. Refusing the write is
        # better than storing a window that cannot contain anything.
        opens_at = _as_dt(old_mem.valid_from if old_mem is not None else None)
        closes_dt = _as_dt(closes_at)
        if opens_at is not None and closes_dt is not None and closes_dt < opens_at:
            raise ValueError(
                f"valid_to {closes_at} is before valid_from {old_mem.valid_from}"  # type: ignore[union-attr]
            )
        known_opens = _as_dt(old_mem.known_from if old_mem is not None else None)
        known_closes = _as_dt(believed_until)
        if known_opens is not None and known_closes is not None and known_closes < known_opens:
            raise ValueError(
                f"known_to {believed_until} is before known_from {old_mem.known_from}"  # type: ignore[union-attr]
            )

        # The replacement inherits the old memory's index terms. Redirecting a hit
        # (D-027) recovers the session but leaves coverage near zero, because the
        # new text genuinely lacks the old question's words -- "main store is
        # MySQL" replaced by "migrated to PostgreSQL" still does not contain
        # "main store". Copying the terms fixes the match, not just the routing.
        #
        # Terms, not content: the old row's token column already carries anything
        # it inherited, so a chain A -> B -> C passes A's vocabulary through C
        # without re-segmenting the whole history each time.
        row = self._db.execute(
            "SELECT tokens, tags FROM memories WHERE id = ?", (old_id,)
        ).fetchone()
        inherited = (row[0] if row else "").split()
        # Kept so the index can be told what the replacement's terms became.
        merged_terms: list[str] | None = None
        if inherited:
            cur = self._db.execute("SELECT tokens FROM memories WHERE id = ?", (new_id,)).fetchone()
            existing = (cur[0] if cur else "").split()
            # dict.fromkeys keeps first-seen order and drops duplicates, so the
            # inherited terms do not multiply the row's length on repeated links.
            merged_terms = list(dict.fromkeys([*existing, *inherited]))
            with self._db:
                self._db.execute(
                    "UPDATE memories SET tokens = ? WHERE id = ?",
                    (" ".join(merged_terms), new_id),
                )

        # The replacement also inherits the old memory's tags, for the same reason
        # it inherits the terms (D-045). A scope label is how a caller says which
        # memories may answer this question; dropping it on the redirect made the
        # correction invisible from the scope that used to hold it -- the same
        # failure D-027 fixed for words. Tags are additive and the duplicate rule
        # is the token one, so a chain still converges.
        inherited_tags = (row[1] if row and row[1] else "").split()
        if inherited_tags:
            cur = self._db.execute("SELECT tags FROM memories WHERE id = ?", (new_id,)).fetchone()
            existing_tags = (cur[0] if cur and cur[0] else "").split()
            merged_tags = " ".join(dict.fromkeys([*existing_tags, *inherited_tags]))
            with self._db:
                self._db.execute("UPDATE memories SET tags = ? WHERE id = ?", (merged_tags, new_id))

        with self._db:
            self._db.execute(
                "UPDATE memories SET superseded_by = ?, valid_to = ?, known_to = ? WHERE id = ?",
                (new_id, closes_at, believed_until, old_id),
            )
        # The index is deferred (see _ensure_chain_fresh), so the in-memory rows
        # have to carry what the database just wrote. Without this the next call's
        # cycle check walks a chain that has already advanced, and a search keeps
        # returning the superseded row.
        if old_mem is not None:
            self._patch(
                dc_replace(
                    old_mem, superseded_by=new_id, valid_to=closes_at, known_to=believed_until
                )
            )
        # The replacement's own columns changed too: it inherited the old row's
        # terms and tags above. Patch its tags here so the row a search returns
        # is not the one row left stale.
        if new_mem is not None:
            cur = self._db.execute("SELECT tags FROM memories WHERE id = ?", (new_id,)).fetchone()
            if cur is not None:
                self._patch(dc_replace(new_mem, tags=tuple(cur[0].split()) if cur[0] else ()))
        # Only the *replacement's* terms moved, and only when it inherited any.
        # Deferring the whole rebuild for that was charging a 368.8 ms index
        # build on the next query to change one row's vocabulary (D-050);
        # ``set_document`` rewrites that row's postings and df in place. It
        # declines when the index cannot be patched (no per-document sequences,
        # unknown id), and an already-dirty index is left dirty on purpose: it
        # is missing rows that no single-row patch can add back.
        if (
            merged_terms is not None
            and not self._dirty
            and not self._index.set_document(new_id, merged_terms)
        ):
            self._dirty = True
        return True

    def unsupersede(self, old_id: str) -> bool:
        """Undo ``old_id``'s link to its replacement.

        Returns False when the id is unknown or was not superseded, rather than
        raising: a caller undoing a cleanup after a crash should not have to
        tell "nothing to undo" from "already undone".

        What this does *not* undo: the terms and tags the replacement inherited
        when the link was made. Both are additive merges into the replacement's
        own columns, and the pre-link values were not recorded, so removing them
        here would be guessing -- it could delete a tag the replacement carried
        before the link ever existed. They are left in place and documented as
        one-way (D-045); a caller that needs them gone has to say which ones.

        History stays consistent either way: ``superseded_by`` is the only field
        search reads to resolve a hit, so clearing it makes the old memory current
        again and the inherited vocabulary becomes harmless surplus.
        """
        self._ensure_chain_fresh()
        mem = self._by_id.get(old_id)
        if mem is None or not mem.superseded_by:
            return False
        with self._db:
            self._db.execute(
                "UPDATE memories SET superseded_by = NULL, valid_to = NULL, known_to = NULL"
                " WHERE id = ?",
                (old_id,),
            )
        # Same reason as supersede: the deferred rebuild means _by_id must
        # reflect the unlink, or a subsequent search keeps withholding a memory
        # the database has already restored. The window reopens with it, or
        # ``as_of`` would still see the old fact as closed. The transaction
        # window reopens too: the store holds the belief again, so asking what
        # it believed last month must include it.
        self._patch(dc_replace(mem, superseded_by=None, valid_to=None, known_to=None))
        # Nothing here touches a memory's terms, so the index is already correct
        # and the past 閳ユ笧ebuild on next query閳?was pure waste -- 375.9 ms of it,
        # measured on 2930 rows (D-050). Visibility is restored by the chain
        # walk in ``search``, which reads ``_by_id``; that map is patched above.
        return True

    def search_judged(
        self,
        query: str,
        judge: object,
        *,
        top_k: int = 5,
        max_checks: int = 3,
    ) -> JudgedResult:
        """Retrieve, then optionally ask a hosted model whether it answers.

        Three outcomes, and the third one is the point:

        - ``found``     -- the judge accepted some session
        - ``not_found`` -- every checked session was rejected
        - ``uncertain`` -- the judge failed for at least one of them

        Collapsing ``uncertain`` into ``not_found`` would turn a network outage
        into a confident "I never recorded this", which is the failure mode this
        whole project exists to prevent. Callers must handle all three.
        """
        result = self.search(query, top_k=top_k)
        if result.empty:
            return JudgedResult(result=result, kept=[], verdict="not_found", checks=0)

        kept: list[Evidence] = []
        failed = 0
        checks = 0
        for item in result.evidence[:max_checks]:
            checks += 1
            try:
                verdict = judge.answer(query, self.session_text(item.session_id))
            except Exception:  # noqa: BLE001 - see below
                # A judge is an optional enhancement. Any fault in it degrades to
                # "no judgement", never to a failed search and never to "not
                # found". The whole three-state design exists so that a judge
                # that cannot answer is visibly uncertain rather than invisible.
                verdict = None
            if verdict is True:
                kept.append(item)
                break
            if verdict is None:
                failed += 1

        if kept:
            outcome = "found"
        elif failed:
            outcome = "uncertain"
        else:
            outcome = "not_found"
        return JudgedResult(result=result, kept=kept, verdict=outcome, checks=checks)

    def session_text(self, session_id: str) -> str:
        """Whole session as one block, in order.

        The judge needs context, not a turn: an answer is often spread across an
        exchange, and judging single turns produced far more false abstentions
        in the benchmark.
        """
        turns = self.session(session_id)
        return "\n".join(f"{m.role}: {m.content}" for m in turns)

    def refresh(self) -> None:
        """Reload from the database, picking up writes by another instance.

        search() and stats() already check PRAGMA data_version and reload when a
        sibling connection has committed. __len__ deliberately does not: the
        pragma costs ~55us, which is fine once per query and not fine once per
        len(). Call this if you need to observe a sibling's writes without
        querying.
        """
        self._reload()

    def _by_session_memory(self, memory_id: str) -> Memory | None:
        """Look up one memory by id across all sessions.

        Linear, and only used by the CLI to pretty-print what it just wrote;
        anything on a hot path should use the index instead.
        """
        self._ensure_fresh()
        return self._by_id.get(memory_id)

    def session(self, session_id: str) -> list[Memory]:
        """Turns in the session, in the order they were written.

        No re-sorting: ``_by_session`` is already in rowid order, and sorting by
        a second-precision timestamp would shuffle turns written in the same
        second.

        Refreshes first. A long-lived MCP server holds one store while writes
        from the CLI or a skill land in the same file; without this, b4a_session
        would answer from a snapshot taken at startup.
        """
        self._ensure_fresh()
        return list(self._by_session.get(session_id, []))
