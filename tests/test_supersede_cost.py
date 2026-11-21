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
        """N links in a row must not cost N rebuilds.

        The bound is 1, not 0: the first call may legitimately need a fresh
        index to answer "is this id already in a chain", and a store that has
        never been read is dirty by construction. What must not happen is a
        rebuild *per call*.
        """
        ids = _seed(store, 200)
        store._ensure_fresh()  # settle the index so the loop starts clean

        read, uninstall = _count_reloads(store)
        try:
            for i in range(50):
                store.supersede(ids[i], ids[i + 1])
            rebuilds = read()
        finally:
            uninstall()

        assert rebuilds <= 1, (
            f"50 supersedes caused {rebuilds} full index rebuilds; "
            "cost is tracking corpus size again"
        )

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

    def test_a_search_after_supersede_still_reads_the_deferred_rebuild(
        self, store: MemoryStore
    ) -> None:
        """The chain path defers the index; the next search must not.

        ``supersede`` merges the old row's tokens into the replacement's
        ``tokens`` column but deliberately does not rebuild BM25. If the
        deferred rebuild were lost rather than merely postponed, the inherited
        vocabulary would never reach the index and D-045's fix would be
        invisible outside this process.
        """
        old = store.add("the main store is MySQL", session_id="old")
        new = store.add("we moved the data elsewhere", session_id="new")
        store.supersede(old, new)

        result = store.search("main store")
        assert result.evidence, "inherited terms never reached the index"
        assert result.evidence[0].session_id == "new"
