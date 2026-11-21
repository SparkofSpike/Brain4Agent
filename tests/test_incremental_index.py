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

import tempfile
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
