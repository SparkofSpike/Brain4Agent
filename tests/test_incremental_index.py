"""A write must not be answered by re-reading the whole corpus.

``add()`` appends the new row to ``_by_session``, ``_id_to_session``, ``_by_id``
and ``_session_text`` directly, and computes its tokens before the INSERT. The
only thing it does not do is put that row into the search index: it sets
``_dirty = True``, and the next ``search()`` pays a full ``_reload()``.

That rebuild re-fetches every row and re-counts every document's terms. It
costs the same whether one row was written or a thousand, and it is paid on the
read path -- after the first of a long run of single-turn writes, every query
in between pays it again.

Measured at HEAD, 2,930 rows in a copy of the real store (median of 5,
three independent runs; the vocabulary is 25,715 terms once the index's
``normalize=stem_term`` is applied, which a probe index must replicate or
its term counts are not comparable):

    SQL fetch           median    27.4 ms
    prepared list       median    22.7 ms
    BM25.index_tokens   median   299.2 ms   <- 80% of the rebuild
    idf full recompute  median     8.7 ms
    one doc's postings  median     0.001 ms

So the expensive part is not the scoring tables (idf, fuzzy vocabulary) but
re-counting terms already counted. Inserting one document into an existing
index is the operation that was missing, and it is two orders of magnitude
cheaper than the loop that recomputes all of them.

These tests count rebuilds rather than assert a wall-clock threshold. A
millisecond bound passes on a fast machine while the quadratic behaviour
remains, and fails on a slow one while the code is correct.
"""

from __future__ import annotations

import math
import tempfile
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import pytest

from brain4agent import MemoryStore
from brain4agent.tokenize import BM25


@pytest.fixture()
def store():
    with tempfile.TemporaryDirectory() as tmp, MemoryStore(Path(tmp) / "brain.db") as s:
        yield s


def _count_reloads(store: MemoryStore) -> tuple[Callable[[], int], Callable[[], None]]:
    """Install a counter on ``_reload`` and return (read, uninstall).

    Patches the bound method on the class, so the count observes the real
    ``_ensure_fresh`` -> ``_reload`` path rather than a stand-in.
    """

    state = {"n": 0}
    original = type(store)._reload

    def counting(self):  # type: ignore[no-untyped-def]
        state["n"] += 1
        return original(self)

    type(store)._reload = counting

    def read() -> int:
        return state["n"]

    def uninstall() -> None:
        type(store)._reload = original

    return read, uninstall


def _seed(store: MemoryStore, n: int) -> None:
    for i in range(n):
        store.add(f"note {i} about the deploy target", session_id=f"s{i}")
    store._ensure_fresh()


class TestWriteDoesNotRebuild:
    def test_searches_around_single_adds_rebuild_nothing(self, store: MemoryStore) -> None:
        """An add-then-search loop must not rebuild per iteration.

        The bound is 1, not 0: the first read after the seed settles the store,
        and a store that has never been read is dirty by construction. What
        must not happen is one rebuild per write-then-read pair -- that is the
        shape of an agent's actual usage, one turn then one question.
        """
        _seed(store, 200)

        read, uninstall = _count_reloads(store)
        try:
            for i in range(20):
                store.add(f"later note {i} about a different topic", session_id=f"x{i}")
                store.search("deploy target")
            n = read()
        finally:
            uninstall()
        assert n <= 1, f"{n} rebuilds for 20 add+search pairs"

    def test_a_single_add_is_visible_to_the_next_search(self, store: MemoryStore) -> None:
        """The cheap path must still answer with the row that was just written."""
        _seed(store, 20)
        mid = store.add("the staging deploy target moved to 192.0.2.9", session_id="s99")
        result = store.search("staging deploy target moved", top_k=5)
        found = [e.memory.id for e in result.evidence]
        assert mid in found, found

    def test_the_incremental_index_agrees_with_a_full_rebuild(self, store: MemoryStore) -> None:
        """Same corpus, same query, same answer -- incremental or rebuilt.

        This is the test that would have caught a wrong posting offset: an
        incremental insert that numbers documents differently from
        ``index_tokens`` scores the same words against the wrong rows, and
        returns *something*, so a "does it find the new row" test passes.
        """
        _seed(store, 30)
        for i in range(10):
            store.add(f"incremental row {i} mentioning postgres and redis", session_id=f"w{i}")
        for q in ("postgres redis", "deploy target", "incremental row"):
            incremental = [
                (e.memory.id, round(e.score, 9)) for e in store.search(q, top_k=10).evidence
            ]

            fresh = MemoryStore(store.path)
            try:
                rebuilt = [
                    (e.memory.id, round(e.score, 9)) for e in fresh.search(q, top_k=10).evidence
                ]
            finally:
                fresh.close()
            assert incremental == rebuilt, q

    def test_a_batch_appends_without_rebuilding_indexes(self, store: MemoryStore) -> None:
        """Bulk import must not pay a full re-index on exit.

        ``batch()`` exists so an import pays one commit instead of one per
        turn. Making ``add`` incremental must not leave the inside of a batch
        on the old path: the rows are already in memory, so a rebuild at the
        end re-counts terms the writes had just counted. Measured on a
        2,930-row copy: 50 batched writes cost 37.7 ms either way, and the
        query after them 393.0 ms -> 16.7 ms.
        """
        _seed(store, 50)
        read, uninstall = _count_reloads(store)
        try:
            with store.batch():
                for i in range(30):
                    store.add(f"batched row {i} mentioning kafka", session_id=f"b{i}")
            store.search("kafka")
            n = read()
        finally:
            uninstall()
        assert n == 0, f"{n} rebuilds for 30 batched adds plus one read"

    def test_a_batch_is_visible_to_the_next_search(self, store: MemoryStore) -> None:
        """The deferred tables must be caught up before the next query reads them.

        ``add_document`` leaves ``_idf`` and ``_avgdl`` describing the corpus
        as it was, and ``search`` is what refreshes them. If that refresh were
        skipped the rows would still be *findable* -- postings are current --
        but scored against a document count that no longer exists.
        """
        _seed(store, 20)
        ids: list[str] = []
        with store.batch():
            for i in range(10):
                ids.append(store.add(f"quarterly report {i} for the northwind account"))
        found = {e.memory.id for e in store.search("northwind quarterly", top_k=10).evidence}
        assert set(ids) <= found, sorted(set(ids) - found)

    def test_a_batch_agrees_with_a_full_rebuild(self, store: MemoryStore) -> None:
        """Batched appends must score identically to a reload of the same rows."""
        _seed(store, 30)
        with store.batch():
            for i in range(10):
                store.add(f"batched row {i} mentioning postgres and redis", session_id=f"w{i}")
        for q in ("postgres redis", "deploy target", "batched row"):
            incremental = [
                (e.memory.id, round(e.score, 12)) for e in store.search(q, top_k=10).evidence
            ]
            fresh = MemoryStore(store.path)
            try:
                rebuilt = [
                    (e.memory.id, round(e.score, 12)) for e in fresh.search(q, top_k=10).evidence
                ]
            finally:
                fresh.close()
            assert incremental == rebuilt, q


class TestBM25AddDocument:
    def test_add_document_extends_the_index_in_place(self) -> None:
        """The new row must be retrievable, and only it.

        The seeded rows deliberately share no term with the query. An earlier
        version of this test seeded "the cache is redis" and then asserted the
        added row won on "redis cache"; BM25's length normalisation makes a
        four-token document outrank a five-token one at equal term frequency,
        so the assertion was measuring document length, not insertion. Only
        one document containing the query terms makes the winner unambiguous.
        """
        index = BM25()
        index.index([("a", "the deploy target, again"), ("b", "a pottery class on tuesday")])
        before = len(index)
        assert index.add_document("c", ["redis", "cache", "redis", "cache"]) is True
        assert len(index) == before + 1
        assert index.search("redis cache")[0][0] == "c"

    def test_an_added_document_scores_like_an_indexed_one(self) -> None:
        """Adding one document must land where the batch indexer would put it.

        Compares against a fresh ``index_tokens`` over the same three rows, so
        a mistake in the position counter or in ``_avgdl`` shows up as a score
        mismatch instead of a vague "it still finds things" pass.
        """
        docs = [
            ("a", ["the", "deploy", "target", "is", "staging"]),
            ("b", ["the", "cache", "layer", "is", "redis"]),
        ]
        index = BM25()
        index.index_tokens(list(docs))
        assert index.add_document("c", ["the", "deploy", "target", "is", "staging", "now"]) is True

        reference = BM25()
        reference.index_tokens([*docs, ("c", ["the", "deploy", "target", "is", "staging", "now"])])

        for q in ("deploy target", "staging", "cache redis"):
            got = [(i, round(s, 9)) for i, s in index.search(q, top_k=10)]
            want = [(i, round(s, 9)) for i, s in reference.search(q, top_k=10)]
            assert got == want, q

    def test_added_documents_do_not_recompute_stats_per_write(self) -> None:
        """The corpus-wide tables must be refreshed lazily, not per append.

        Recomputing them inside ``add_document`` was correct but quadratic in
        a batch: fifty rows meant fifty full table rebuilds for one final
        value. The flag is what makes that visible.
        """
        index = BM25()
        index.index_tokens([(f"s{i}", ["deploy", "target", f"n{i}"]) for i in range(20)])
        assert index._stats_stale is False
        for i in range(5):
            assert index.add_document(f"row{i}", ["kafka", "consumer"]) is True
        assert index._stats_stale is True
        index.search("kafka consumer")
        assert index._stats_stale is False

    def test_add_document_keeps_proximity_usable(self) -> None:
        """The sequence cache must grow with the index or proximity silently dies.

        ``search`` falls back to plain BM25 when ``len(_seqs) != _n``, so a
        stale sequence list does not raise -- it just removes a signal nobody
        is looking at.
        """
        index = BM25(proximity_bonus=1.0, proximity_min_terms=2, proximity_min_doc_tokens=1)
        index.index([("a", "alpha beta gamma delta epsilon")])
        index.add_document("b", ["alpha", "beta", "gamma", "delta", "epsilon"])
        assert len(index._seqs) == len(index) == 2

    def test_add_document_is_idempotent_by_id(self) -> None:
        """The same id twice must not be counted as two documents.

        ``_by_id`` is the store's row identity and the index is keyed by
        position, so a duplicate id would make one row appear at two
        positions -- double its df contribution and shift every later
        position by one.
        """
        index = BM25()
        index.index([("a", "alpha beta")])
        assert index.add_document("a", ["gamma", "delta"]) is False
        assert len(index) == 1
        assert index._docs[0] == {"alpha": 1, "beta": 1}


class TestBM25SetDocument:
    """Replacing a document's terms must land where a rebuild would.

    ``supersede`` rewrites the replacement row's token column so it inherits
    the replaced memory's words (D-027), and the index used to answer that
    with a full rebuild -- 368.8 ms on the next query (D-050). ``set_document``
    touches only the terms that differ, which is cheap and easy to get subtly
    wrong: the failure mode is an idf that describes a corpus which never
    existed, and no query on the touched terms reveals it.
    """

    @staticmethod
    def _reference(items: list[tuple[str, list[str]]], **kwargs: float) -> BM25:
        """A fresh index over the same rows, as ``index_tokens`` would build it."""
        ref = BM25(**kwargs)  # type: ignore[arg-type]
        ref.index_tokens(list(items))
        return ref

    @staticmethod
    def _scores(index: BM25, query: str, k: int = 10) -> list[tuple[str, float]]:
        """Scores rounded to nine places, so float last-bit drift is not a failure."""
        return [(i, round(s, 9)) for i, s in index.search(query, top_k=k)]

    def test_a_replaced_document_scores_like_a_rebuilt_one(self) -> None:
        """The whole point: in-place replacement must equal a full rebuild.

        The replacement changes length, drops a term the corpus still has in
        other rows, and introduces a term no row had. All three move ``_df``
        differently, so a df bookkeeping error shows up as a different score.
        """
        docs = [
            ("a", ["the", "deploy", "target", "is", "staging"]),
            ("b", ["the", "cache", "layer", "is", "redis"]),
            ("c", ["the", "deploy", "target", "is", "production"]),
        ]
        index = BM25()
        index.index_tokens(list(docs))
        replacement = ["the", "rollback", "plan", "mentions", "staging", "and", "redis"]
        assert index.set_document("b", replacement) is True

        ref = self._reference([docs[0], ("b", replacement), docs[2]])
        for q in ("deploy target", "redis staging", "rollback plan", "cache layer"):
            assert self._scores(index, q) == self._scores(ref, q), q

    def test_df_counts_documents_not_occurrences(self) -> None:
        """``_df`` moves by one per term present in exactly one version.

        Adjusted by tf difference it would say a term appears in more
        documents than exist, and every idf would be wrong while every query
        still returned a plausible ranking. Two cases are needed: a term whose
        tf goes to zero (only the retired branch runs) and a term whose tf
        merely shrinks (the term stays, so df must not move at all).
        """
        # A term only the old version carried, with tf > 1, so a tf-shaped
        # decrement would show up as df = -1 or df = 2 instead of df = 1.
        index = BM25()
        index.index_tokens(
            [
                ("a", ["redis", "redis", "redis", "cache"]),
                ("b", ["redis", "cache"]),
            ]
        )
        assert index._df["redis"] == 2
        assert index.set_document("a", ["cache"] + ["filler"] * 3) is True
        assert index._df["redis"] == 1

        # Same term in both versions with a different tf: df is unchanged.
        index.set_document("a", ["redis", "redis", "redis", "cache"])
        assert index._df["redis"] == 2
        assert index._df["cache"] == 2

        ref = self._reference(
            [("a", ["redis", "redis", "redis", "cache"]), ("b", ["redis", "cache"])]
        )
        assert index._df == ref._df

    def test_posting_lists_agree_with_a_rebuild(self) -> None:
        """df keys, df values and posting lists must match a rebuild exactly."""
        docs = [
            ("a", ["kafka", "consumer", "alert"]),
            ("b", ["kafka", "consumer", "offset", "reset", "lag"]),
            ("c", ["postgres", "migration", "rollback"]),
        ]
        index = BM25()
        index.index_tokens(list(docs))
        replacement = ["kafka", "consumer", "offsets", "lag", "lag", "lag", "alert", "again"]
        assert index.set_document("b", replacement) is True

        ref = self._reference([docs[0], ("b", replacement), docs[2]])
        assert index._df == ref._df, (index._df, ref._df)
        assert set(index._postings) == set(ref._postings)
        for term in ref._postings:
            assert sorted(index._postings[term]) == sorted(ref._postings[term]), term
        # A term both versions carry must have its tf rewritten, not left stale:
        # "lag" goes from absent to tf=3 in this row.
        assert (index._order["b"], 3) in index._postings["lag"]

    def test_retiring_a_term_removes_it_from_the_vocabulary(self) -> None:
        """A term only one row carried must leave ``_df`` and ``_postings``.

        Leaving a df of zero behind keeps the term in the fuzzy vocabulary as a
        candidate for misspellings, and a df that survives in ``_df`` would
        make a later query score it. ``_idf`` cannot hold it either: every
        write empties that cache, so only terms a query asks about reappear.
        """
        index = BM25()
        index.index([("a", "pottery class on tuesday"), ("b", "deploy target staging")])
        assert index.set_document("a", ["deploy", "target", "staging"]) is True
        # ``_df`` and ``_postings`` are patched in place, so they are correct
        # immediately; ``_idf`` is deferred to the next query by design.
        assert "pottery" not in index._df
        assert "pottery" not in index._postings
        assert index._stats_stale is True
        index.search("deploy target")
        assert "pottery" not in index._idf

    def test_an_unknown_id_is_refused_without_touching_the_index(self) -> None:
        """A miss must be a no-op, not a silent append.

        ``_order`` is the only source of position, so a miss has nowhere to
        write; returning False is the contract ``add_document`` also uses.
        """
        index = BM25()
        index.index([("a", "alpha beta")])
        before = (len(index), dict(index._df), Counter(index._lens))
        assert index.set_document("nope", ["gamma"]) is False
        assert (len(index), dict(index._df), Counter(index._lens)) == before

    def test_the_stats_flag_defers_table_recomputation(self) -> None:
        """One replacement must not do the corpus-wide work inline.

        ``_avgdl`` depends on every stored length, so it is reshaped on the
        next query rather than per replacement -- the same contract
        ``add_document`` honours. The idf cache is emptied at write time
        instead, because holding values computed for the old ``_n`` is exactly
        what a stale flag warns against.
        """
        index = BM25()
        index.index_tokens([(f"s{i}", ["deploy", "target", f"n{i}"]) for i in range(20)])
        assert index._stats_stale is False
        assert index.set_document("s3", ["kafka", "consumer"]) is True
        assert index._stats_stale is True
        index.search("kafka consumer")
        assert index._stats_stale is False

    def test_proximity_uses_the_replaced_sequence(self) -> None:
        """The sequence cache must carry the new terms, or proximity silently dies.

        ``search`` falls back to plain BM25 when ``len(_seqs) != _n``, so a
        stale sequence list does not raise -- it just drops a signal. The
        concentration difference here is what proximity measures.
        """
        docs = [
            ("scattered", "alpha " + " ".join(["filler"] * 30) + " beta gamma delta epsilon"),
            ("concentrated", "alpha beta gamma delta epsilon"),
        ]
        index = BM25(proximity_bonus=3.0, proximity_min_terms=5)
        index.index(docs)
        assert len(index._seqs) == len(index) == 2
        assert index.set_document("scattered", ["alpha", "beta", "gamma", "delta", "epsilon"])
        assert index._seqs[index._order["scattered"]] == [
            "alpha",
            "beta",
            "gamma",
            "delta",
            "epsilon",
        ]
        assert len(index._seqs) == len(index)

    def test_phrase_pairs_are_replaced_not_accumulated(self) -> None:
        """Phrase postings for the row must describe only its current terms.

        A pair left behind by the retired terms keeps pointing at this row, so
        a query for the old phrasing still finds it.
        """
        index = BM25(phrase_bonus=1.0, proximity_bonus=1.0, proximity_min_terms=2)
        index.index([("a", "deploy target staging"), ("b", "redis cache layer")])
        assert index.set_document("b", ["deploy", "target", "staging"]) is True

        ref = self._reference(
            [("a", ["deploy", "target", "staging"]), ("b", ["deploy", "target", "staging"])],
            phrase_bonus=1.0,
            proximity_bonus=1.0,
            proximity_min_terms=2,
        )
        assert set(index._pair_postings) == set(ref._pair_postings)
        for pair in ref._pair_postings:
            assert sorted(index._pair_postings[pair]) == sorted(ref._pair_postings[pair]), pair
        for q in ("deploy target", "redis cache", "target staging"):
            assert self._scores(index, q) == self._scores(ref, q), q

    def test_phrase_without_a_sequence_cache_is_refused(self) -> None:
        """With phrase on and proximity off there is nothing to unpick.

        The old bigrams are only recoverable from ``_seqs``, which is built for
        the proximity path alone. Refusing keeps the caller on the rebuild path
        instead of leaving a phrase posting that points at this row without
        describing it -- and the refusal must come before any mutation.
        """
        index = BM25(phrase_bonus=1.0)
        index.index([("a", "deploy target staging"), ("b", "redis cache layer")])
        assert index._seqs == []
        before = (len(index), dict(index._df), list(index._lens), dict(index._pair_postings))
        assert index.set_document("a", ["kafka", "consumer"]) is False
        assert (
            len(index),
            dict(index._df),
            list(index._lens),
            dict(index._pair_postings),
        ) == before


class TestIdfIsComputedOnDemand:
    """A write invalidates idf; rebuilding it whole is work no query reads.

    Every idf entry contains ``_n``, so one append or replacement moves all of
    them, and the refresh was a logarithm per vocabulary entry. A query reads
    ten terms. Measured on a 2,978-row copy of the real store: 11.45 ms to
    rebuild the 31,133-term table, 0.40 ms to compute the ten terms a real
    query actually touches -- and 12.66 ms was paid on the first query after
    every ``supersede``.

    These tests pin behaviour rather than milliseconds: which entries exist
    after a query, and that a lazily computed value is identical to the one a
    full table would have held. A timing bound would pass on a fast machine
    while the full rebuild remained.
    """

    def test_indexing_does_not_build_the_table(self) -> None:
        """``index_tokens`` must not precompute idf it will never be asked for.

        The table is a snapshot of ``_n`` and every df, so the first write
        throws the whole thing away. Building it at index time is paying twice
        for one snapshot.
        """
        index = BM25()
        index.index_tokens([(f"s{i}", [f"term{i}", "deploy"]) for i in range(50)])
        assert len(index._df) > 40
        assert index._idf == {}

    def test_a_refresh_after_a_replacement_touches_only_the_query_terms(self) -> None:
        """The query after ``set_document`` must not rebuild the vocabulary.

        ``supersede`` lands here, and the 12.66 ms was measured on exactly this
        path: write, then ask.
        """
        index = BM25()
        index.index_tokens([(f"s{i}", ["deploy", "target", f"term{i}"]) for i in range(200)])
        assert index.set_document("s1", ["kafka", "consumer"]) is True
        assert index._stats_stale is True
        index.search("kafka consumer")
        assert index._stats_stale is False
        # ~202 terms in the vocabulary; a query needs its own handful.
        assert len(index._df) > 150
        assert len(index._idf) <= 4

    def test_a_lazy_value_equals_the_full_recomputation(self) -> None:
        """On-demand and full-table values must agree bit for bit.

        They are the same expression, so the only way they can differ is if the
        lazy path uses a different one -- which is what the rejected algebraic
        split did: ``log(N+1) - log(df+0.5)`` moved 44% of entries in the last
        bits and flips ties.
        """
        index = BM25()
        index.index_tokens(
            [
                ("a", ["deploy", "target", "staging"]),
                ("b", ["redis", "cache", "layer"]),
                ("c", ["deploy", "target", "prod"]),
            ]
        )
        lazy = index.search("deploy target")
        index._idf = {
            term: math.log(1.0 + (len(index) - df + 0.5) / (df + 0.5))
            for term, df in index._df.items()
        }
        full = index.search("deploy target")
        assert lazy == full
        assert index._idf["deploy"] == math.log(1.0 + (3 - 2 + 0.5) / (2 + 0.5))


class TestFuzzyVocabularyIsBuiltOnFirstUse:
    """The fuzzy table is a corpus-wide walk nothing Chinese reads (D-053).

    ``_touch_stats`` used to rebuild it after every write: 2.08 ms of a 2.11 ms
    refresh on a 2,979-row store, to answer a question no Chinese query asks.
    ``_expand`` walks the table for a term only after four guards, and a Chinese
    query word fails the ASCII one -- three real queries over this store put 0
    terms into that walk.

    These tests pin *when the table exists*, not milliseconds. A timing bound
    would pass on a fast machine with the eager build still in place.
    """

    def test_indexing_leaves_the_table_unbuilt(self) -> None:
        """``index_tokens`` must not build a table the next query may not read."""
        index = BM25(fuzzy=True)
        index.index_tokens([(f"s{i}", [f"term{i}", "deploy"]) for i in range(50)])
        assert len(index._df) > 40
        assert index._fuzzy_vocab is None

    def test_a_chinese_query_does_not_build_the_table(self) -> None:
        """The path being saved is exactly this one: the guards skip every term.

        If a Chinese query built the table the deferral would buy nothing for
        the queries this store actually serves.
        """
        index = BM25(fuzzy=True, index_fn=lambda t: t, query_fn=lambda t: t)
        index.index_tokens([("a", ["deploy", "目标", "回滚"]), ("b", ["redis", "部署"])])
        assert index._fuzzy_vocab is None
        index.search("部署目标是什么")
        assert index._fuzzy_vocab is None

    def test_a_misspelled_word_builds_the_table_and_still_expands(self) -> None:
        """Deferral must not amputate the correction path it defers.

        'retreival' is six letters, ASCII, alphabetic and absent from the
        corpus, so it reaches the walk and must still find 'retrieval'.
        """
        index = BM25(fuzzy=True, index_fn=lambda t: t, query_fn=lambda t: t)
        index.index_tokens([("a", ["retrieval", "pipeline"]), ("b", ["retrieval"])])
        assert index._fuzzy_vocab is None
        assert "retrieval" in index._expand(["retreival"])
        assert index._fuzzy_vocab is not None

    def test_a_write_drops_a_table_that_was_already_built(self) -> None:
        """A stale table is a wrong answer, so a write must clear it too."""
        index = BM25(fuzzy=True, index_fn=lambda t: t, query_fn=lambda t: t)
        index.index_tokens(
            [
                (
                    "a",
                    ["retrieval"],
                ),
                ("b", ["cache"]),
            ]
        )
        index._expand(["retreival"])
        assert index._fuzzy_vocab is not None
        assert index.add_document("c", ["database"]) is True
        assert index._fuzzy_vocab is None

    def test_an_empty_corpus_is_not_the_same_as_an_unbuilt_table(self) -> None:
        """``None`` means 'nobody asked'; ``{}`` means 'asked, nothing matched'.

        Conflating them makes ``_expand`` mistake an empty corpus for a
        not-yet-built table and silently drop the correction path.
        """
        index = BM25(fuzzy=True, index_fn=lambda t: t, query_fn=lambda t: t)
        index.index_tokens([])
        assert index._fuzzy_vocab is None
        assert index._fuzzy_candidates() == {}
        # A misspelling against an empty corpus has nothing to match, and that
        # must be a clean no-op rather than an exception.
        assert index._expand(["retreival"]) == ["retreival"]

    def test_the_deferred_build_equals_an_eager_build(self) -> None:
        """First-use and build-immediately must produce the same table.

        Not a laziness assertion: it is what would catch a deferral that forgot
        to include a term, or one that mixed the two path's filters.
        """
        rows = [
            ("a", ["retrieval", "pipeline"]),
            ("b", ["retrieval", "index"]),
            ("c", ["database", "layer"]),
        ]
        deferred = BM25(fuzzy=True, index_fn=lambda t: t, query_fn=lambda t: t)
        deferred.index_tokens(rows)
        lazy = dict(deferred._fuzzy_candidates())

        eager = BM25(fuzzy=True, index_fn=lambda t: t, query_fn=lambda t: t)
        eager.index_tokens(rows)
        full = {
            term: df
            for term, df in eager._df.items()
            if len(term) >= 5 and term.isascii() and term.isalpha()
        }
        assert lazy == full


class TestFuzzyOffNeverBuildsTheTable:
    """``fuzzy=False`` must short-circuit on the flag, not on the table's state.

    ``BM25`` defaults to ``fuzzy=False`` and several benchmarks construct it bare,
    while ``store.py`` builds its index with ``fuzzy=True``. ``_expand``'s guard
    reads ``self.fuzzy``, so a non-fuzzy index never reaches the walk at all.
    Reading the table's state instead would give the same answer only for as long
    as nothing else had built it -- an invariant worth stating outright rather
    than inferring from unrelated passes elsewhere in this file.
    """

    def test_a_bare_index_does_not_expand_or_build(self) -> None:
        index = BM25(index_fn=lambda t: t, query_fn=lambda t: t)
        index.index_tokens([("a", ["retrieval", "pipeline"])])
        assert index._fuzzy_vocab is None
        # Six letters, ASCII, alphabetic and absent from the corpus: every guard
        # the walk needs is satisfied, so only the ``fuzzy`` flag can stop it.
        assert index._expand(["retreival"]) == ["retreival"]
        assert index._fuzzy_vocab is None

    def test_a_bare_index_does_not_expand_even_with_a_built_table(self) -> None:
        """The case that separates the flag guard from the table-state guard.

        The pre-D-053 guard was ``if not self._fuzzy_vocab``, which is also true
        for an unbuilt table -- so it happened to behave on a *fresh* index. Where
        it differs is a built table on a non-fuzzy index: reading the flag keeps
        the correction off, reading the table turns it on for a caller who never
        asked for it.
        """
        index = BM25(index_fn=lambda t: t, query_fn=lambda t: t)
        index.index_tokens([("a", ["retrieval"])])
        built = index._fuzzy_candidates()
        assert built  # the table exists and holds 'retrieval'
        assert index._expand(["retreival"]) == ["retreival"]

    def test_a_bare_index_invents_no_correction_in_results(self) -> None:
        """The observable half: a misspelling must not match anything with fuzzy off.

        This one goes through ``search``, so it keeps the default ``query_fn``:
        the identity lambda the ``_expand`` tests use returns a *string*, which
        ``search`` iterates character by character. That cost a first red run
        here where the cause looked like fuzzy and was not.
        """
        index = BM25(index_fn=lambda t: t)
        index.index_tokens([("a", ["retrieval"]), ("b", ["cache"])])
        assert index.search("retreival") == []
        assert index.search("retrieval")[0][0] == "a"
