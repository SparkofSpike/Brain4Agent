"""supersede must not pay a full index rebuild per call.

``supersede()`` opened with ``_ensure_fresh()`` and closed by setting
``_dirty = True``, so every call in a loop rebuilt the entire index on entry.
``add()`` does not do this -- it appends the new row to the in-memory index
directly and defers the rebuild -- which is why a bulk import is O(n) and a
bulk supersede was O(n^2) in the corpus size.

Measured at HEAD before the fix, 3,000 memories:

    add        0.42 ms/call   (constant)
    supersede 91.22 ms/call   (linear in corpus size)

The failure is not that supersede is slow on its own terms -- it is that its
cost tracks a number it never needed. It reads tokens and tags from SQLite and
only needs the chain, both of which are available without the search index.

These tests count rebuilds rather than assert a wall-clock threshold. A
millisecond bound would pass on a fast machine while the O(n^2) behaviour
remained, and would fail on a slow one while the code was correct.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from pathlib import Path

import pytest

from brain4agent import MemoryStore


@pytest.fixture()
def store():
    with tempfile.TemporaryDirectory() as tmp, MemoryStore(Path(tmp) / "brain.db") as s:
        yield s


def _count_reloads(store: MemoryStore) -> tuple[Callable[[], int], Callable[[], None]]:
    """Install a counter on ``_reload`` and return (read, uninstall).

    Patches the bound method on the class, so the counting observes the real
    ``_ensure_fresh`` -> ``_reload`` path rather than a stand-in. The call
    returns a callable so the counter stays readable after uninstalling.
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


def _seed(store: MemoryStore, n: int) -> list[str]:
    for i in range(n):
        store.add(f"note {i} about the deploy target", session_id=f"s{i}")
    return [r[0] for r in store._db.execute("SELECT id FROM memories ORDER BY rowid").fetchall()]


class TestSupersedeDoesNotRebuild:
    def test_a_run_of_supersedes_rebuilds_at_most_once(self, store: MemoryStore) -> None:
        """N links in a row, then a read, must not cost a rebuild.

        Counting ``_reload`` during the loop alone proves nothing: the link
        path goes through ``_ensure_chain_fresh``, which never looks at
        ``_dirty``, so 50 links cost 0 rebuilds whether or not ``supersede``
        marks the index dirty. Verified by mutation -- setting ``_dirty = True``
        instead of patching a row left this test green. The read is what turns
        the flag into a rebuild, so the read has to be inside the counted
        window.
        """
        ids = _seed(store, 200)
        store._ensure_fresh()  # settle the index so the loop starts clean

        read, uninstall = _count_reloads(store)
        try:
            for i in range(50):
                store.supersede(ids[i], ids[i + 1])
            store.search("deploy target")
            rebuilds = read()
        finally:
            uninstall()

        assert rebuilds == 0, (
            f"50 supersedes plus one read caused {rebuilds} full index rebuilds; "
            "the chain path is dirtying the index again"
        )

    def test_a_chain_call_does_not_pay_for_a_dirty_index(self, store: MemoryStore) -> None:
        """A dirty index is the next *search's* debt, not the chain's.

        The two entry points differ in one condition: ``_ensure_fresh`` reloads
        when ``_dirty`` is set, ``_ensure_chain_fresh`` does not. Replacing the
        entry with ``_ensure_fresh`` is therefore invisible in the ordinary
        counting test, because seeding with ``add`` leaves the index clean and
        the extra branch short-circuits. This is the state that separates them,
        and without this case the choice of entry point is unobservable --
        measured: with that mutation applied, every other case in this file
        stayed green while this one went red.

        ``_dirty = True`` is reachable in production: ``add_document`` and
        ``set_document`` both return False when the index cannot be patched,
        and the rows they would have added are exactly what a rebuild exists to
        recover.
        """
        ids = [
            store.add(f"note {i} about the deploy target", session_id=f"s{i}") for i in range(40)
        ]
        store._ensure_fresh()
        store._dirty = True

        read, uninstall = _count_reloads(store)
        try:
            store.supersede(ids[0], ids[1])
            chain_reloads = read()
            store.search("deploy target", top_k=1)
            search_reloads = read() - chain_reloads
        finally:
            uninstall()

        assert chain_reloads == 0, (
            f"a supersede on a dirty index caused {chain_reloads} reloads; the "
            "chain path only needs _by_id, which no write leaves stale"
        )
        assert search_reloads == 1, (
            "the debt must still be paid by the read that needs the index, "
            f"got {search_reloads} reloads"
        )

    def test_an_unsupersede_does_not_pay_for_a_dirty_index(self, store: MemoryStore) -> None:
        """Same separation on the undo path."""
        ids = [
            store.add(f"note {i} about the deploy target", session_id=f"s{i}") for i in range(40)
        ]
        store.supersede(ids[0], ids[1])
        store._ensure_fresh()
        store._dirty = True

        read, uninstall = _count_reloads(store)
        try:
            store.unsupersede(ids[0])
            chain_reloads = read()
            store.search("deploy target", top_k=1)
            search_reloads = read() - chain_reloads
        finally:
            uninstall()

        assert chain_reloads == 0, f"an unsupersede on a dirty index caused {chain_reloads} reloads"
        assert search_reloads == 1, f"the search paid {search_reloads} reloads, expected 1"

    def test_correctness_survives_without_the_rebuild(self, store: MemoryStore) -> None:
        """The fix must not trade correctness for speed.

        After a chain is built with no rebuild in between, a search must still
        resolve the original wording to the newest memory and must not return
        the superseded ones.
        """
        old = store.add("the main store is MySQL", session_id="old")
        mid = store.add("migrated to PostgreSQL", session_id="mid")
        new = store.add("actually we settled on SQLite", session_id="new")
        store.supersede(old, mid)
        store.supersede(mid, new)

        result = store.search("main store")
        assert result.evidence, "the chain became unfindable after the fix"
        assert result.evidence[0].session_id == "new"
        assert all(e.session_id != "old" for e in result.evidence)

    def test_cycle_guard_still_works(self, store: MemoryStore) -> None:
        """A cycle must be refused even though the guard no longer reads the index."""
        a = store.add("a", session_id="a")
        b = store.add("b", session_id="b")
        store.supersede(a, b)
        with pytest.raises(ValueError, match="cycle"):
            store.supersede(b, a)

    def test_unknown_id_still_returns_false(self, store: MemoryStore) -> None:
        a = store.add("a", session_id="a")
        assert store.supersede(a, "nope") is False
        assert store.supersede("nope", a) is False


class TestUnsupersedeDoesNotRebuild:
    def test_a_run_of_unsupersedes_rebuilds_at_most_once(self, store: MemoryStore) -> None:
        ids = _seed(store, 200)
        for i in range(50):
            store.supersede(ids[i], ids[i + 1])
        store._ensure_fresh()

        read, uninstall = _count_reloads(store)
        try:
            for i in range(50):
                store.unsupersede(ids[i])
            rebuilds = read()
        finally:
            uninstall()

        assert rebuilds <= 1, f"50 unsupersedes caused {rebuilds} full index rebuilds"

    def test_the_unlink_is_visible_to_the_very_next_link(self, store: MemoryStore) -> None:
        """``unsupersede`` must clear the link in memory, not just in SQLite.

        The cycle guard walks ``_by_id`` and the next call runs before any
        search has had a chance to rebuild it. So undoing a link and immediately
        linking the other way round is the one sequence where the deferred
        rebuild cannot cover for a stale in-memory row: the guard would read
        ``A -> B`` still in place and refuse the now-legal ``B -> A``.
        """
        a = store.add("a", session_id="a")
        b = store.add("b", session_id="b")
        store.supersede(a, b)
        store.unsupersede(a)

        # Legal in the database now (A points at nothing), so it must not be
        # refused as a cycle read from an in-memory row that was never patched.
        assert store.supersede(b, a) is True

    def test_the_unlink_reaches_a_search_without_a_prior_read(self, store: MemoryStore) -> None:
        """And the restored memory must come back in a search exactly then."""
        old = store.add("the deploy target is staging", session_id="old")
        new = store.add("the deploy target is production", session_id="new")
        store.supersede(old, new)
        store.unsupersede(old)

        result = store.search("deploy target")
        assert any(e.session_id == "old" for e in result.evidence), (
            "the unsuperseded memory stayed hidden to the search that followed it"
        )


class TestChainFreshnessAcrossConnections:
    """The deferral is only safe because this process tracks its own writes.

    ``_ensure_chain_fresh`` skips the rebuild it cannot justify locally, so the
    one case it must still catch is a *different* connection committing. If
    that stopped being detected, a long-lived store would accept a link into a
    chain it believes is empty, and the cycle guard would quietly stop working.
    """

    def test_another_connection_s_commit_is_still_noticed(self, store: MemoryStore) -> None:
        db_path = store._db.execute("PRAGMA database_list").fetchone()[2]
        a = store.add("the main store is MySQL", session_id="a")

        # A second store on the same file models the other process: it reads
        # the first connection's rows and then commits its own.
        with MemoryStore(db_path) as other:
            other._ensure_fresh()
            b = other.add("migrated to PostgreSQL", session_id="b")
            other.supersede(a, b)

        # This process never saw that link, so its _by_id must be refreshed
        # before the cycle guard can be trusted.
        with pytest.raises(ValueError, match="cycle"):
            store.supersede(b, a)

    def test_the_inherited_terms_reach_the_index_without_a_rebuild(
        self, store: MemoryStore
    ) -> None:
        """The replacement's own index entry must carry the inherited terms.

        A search is not enough to prove it. ``search`` redirects a hit on a
        superseded memory to its replacement (D-027), so a query for the old
        wording returns the new row *whether or not* the index was ever told
        the new row acquired that wording. Verified by mutation: removing the
        ``set_document`` call left a search-based assertion green.

        What D-045 is actually about is coverage: the replacement's own index
        entry has to contain the old vocabulary, so the new row is findable by
        the old words even when nothing points at it. That is checked here on
        the index itself.
        """
        old = store.add("the main store is MySQL", session_id="old")
        new = store.add("we moved the data elsewhere", session_id="new")
        store.supersede(old, new)
        store._ensure_fresh()

        # The store may decline the in-place patch only when the index has no
        # per-document sequences; here it must not have declined.
        assert not store._dirty, "the chain path dirtied the index instead of patching it"
        idx = store._index._order[new]
        inherited = store._db.execute(
            "SELECT tokens FROM memories WHERE id = ?", (new,)
        ).fetchone()[0]
        assert "main" in inherited.split(), "the tokens column never got the merge"
        posted_terms = {
            term
            for term, postings in store._index._postings.items()
            if idx in [d for d, _ in postings]
        }
        assert "main" in posted_terms, (
            "the replacement's index entry lacks the inherited term 'main'; "
            "a search would only find it by redirection, not by coverage"
        )
        assert "mysql" in posted_terms, "coverage is partial: 'mysql' did not carry over"
