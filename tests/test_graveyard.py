"""Forgetting must be reversible, or it is deletion with a friendly name.

Every delete path in the store used to be final. `prune_by_weight` said so in
its own docstring ("Deleting is irreversible") and the only guard against
losing the store was a count-based refusal -- useful for stopping a wipe, no
help at all after one.

These tests cover the property that makes the guards sufficient: whatever a
delete path takes is still on disk, and can be put back as the same memory.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from brain4agent.store import GRAVEYARD_CAP, MemoryStore


@pytest.fixture()
def store(tmp_path: Path):
    path = tmp_path / "grave.db"
    with MemoryStore(path) as s:
        s.add("部署目录在 /opt/demo-app", session_id="s1", role="assistant")
        s.add("retries need a backoff, not a fixed sleep", session_id="s2", role="user")
        s.add("the deploy step is documented in docs/deploy.md", session_id="s2", role="assistant")
        yield s


class TestArchive:
    def test_forget_archives_before_deleting(self, store: MemoryStore) -> None:
        assert store.graveyard_size() == 0
        removed = store.forget_session("s1")
        assert removed == 1
        assert store.graveyard_size() == 1
        assert [g["reason"] for g in store.grave()] == ["forget_session"]

    def test_prune_archives_every_dropped_session(self, store: MemoryStore) -> None:
        # s1 holds one turn, s2 holds two. Keeping one session drops s1's single
        # turn, so the graveyard holds that one row.
        removed = store.prune(keep_sessions=1)
        assert removed == 1
        assert store.graveyard_size() == 1
        assert {g["reason"] for g in store.grave()} == {"prune"}

    def test_dry_run_archives_nothing(self, store: MemoryStore) -> None:
        """A dry run reports; it must not leave a record as if it had acted."""
        store.prune_by_weight(dry_run=True)
        assert store.graveyard_size() == 0

    def test_a_refused_prune_archives_nothing(self, tmp_path: Path) -> None:
        """The guard raising means nothing was deleted, so nothing is archived.

        The guard only stands up at MIN_ROWS_FOR_GUARD rows, so this needs a
        store past that threshold rather than the three-row fixture.
        """
        path = tmp_path / "guard.db"
        with MemoryStore(path) as s:
            for i in range(20):
                s.add(f"memory {i}", session_id=f"s{i}", role="user")
            s.decay(protect_accessed=False)
            with pytest.raises(ValueError):
                s.prune_by_weight(floor=0.99, max_fraction=0.01)
            assert s.graveyard_size() == 0
            assert len(s) == 20

    def test_graveyard_is_newest_first(self, store: MemoryStore) -> None:
        store.forget_session("s1")
        rows = store.grave()
        assert len(rows) == 1
        assert rows[0]["reason"] == "forget_session"


class TestStats:
    def test_stats_reports_archived_rows(self, store: MemoryStore) -> None:
        """A store that only counts live rows looks empty after a prune.

        Without this the user sees turns 0 / sessions 0 and no sign that two
        hundred memories are sitting on disk.
        """
        assert store.stats()["graveyard"] == 0
        store.forget_session("s1")
        assert store.stats()["graveyard"] == 1
        store.restore(session_id="s1")
        assert store.stats()["graveyard"] == 0

    def test_cli_stats_shows_archived_count(self, tmp_path: Path) -> None:
        db = tmp_path / "stats.db"
        with MemoryStore(db) as s:
            s.add("部署目录在 /opt/demo-app", session_id="s1", role="assistant")
            s.forget_session("s1")
        result = subprocess.run(
            [sys.executable, "-X", "utf8", "-m", "brain4agent", "--db", str(db), "stats"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=120,
        )
        assert result.returncode == 0
        assert "archived 1" in result.stdout


class TestCap:
    """The archive must stay bounded, or it is a second copy of the store."""

    def test_growth_stops_at_the_cap(self, tmp_path: Path) -> None:
        db = tmp_path / "cap.db"
        with MemoryStore(db) as s:
            for round_no in range(25):
                for i in range(50):
                    s.add(f"r{round_no}-{i}", session_id=f"r{round_no}x{i}", role="user")
                s.prune(keep_sessions=5)
            assert s.graveyard_size() == GRAVEYARD_CAP, s.graveyard_size()

    def test_newest_tombstones_are_kept(self, tmp_path: Path) -> None:
        db = tmp_path / "cap2.db"
        with MemoryStore(db) as s:
            for round_no in range(25):
                for i in range(50):
                    s.add(f"r{round_no}-{i}", session_id=f"r{round_no}x{i}", role="user")
                s.prune(keep_sessions=5)
            rows = s.grave(limit=3)
            assert rows[0]["session_id"].startswith("r24"), rows[0]

    def test_the_recent_batch_is_still_restorable(self, tmp_path: Path) -> None:
        db = tmp_path / "cap3.db"
        with MemoryStore(db) as s:
            for round_no in range(25):
                for i in range(50):
                    s.add(f"r{round_no}-{i}", session_id=f"r{round_no}x{i}", role="user")
                s.prune(keep_sessions=5)
            assert s.restore(session_id="r24x7") == 1

    def test_expired_tombstones_cannot_be_restored(self, tmp_path: Path) -> None:
        db = tmp_path / "cap4.db"
        with MemoryStore(db) as s:
            for round_no in range(25):
                for i in range(50):
                    s.add(f"r{round_no}-{i}", session_id=f"r{round_no}x{i}", role="user")
                s.prune(keep_sessions=5)
            assert s.restore(session_id="r0x7") == 0

    def test_cap_holds_after_reopening(self, tmp_path: Path) -> None:
        db = tmp_path / "cap5.db"
        with MemoryStore(db) as s:
            for round_no in range(25):
                for i in range(50):
                    s.add(f"r{round_no}-{i}", session_id=f"r{round_no}x{i}", role="user")
                s.prune(keep_sessions=5)
        with MemoryStore(db) as s:
            assert s.graveyard_size() <= GRAVEYARD_CAP

    def test_grave_reports_newest_first_within_one_batch(self, tmp_path: Path) -> None:
        """A single prune stamps every tombstone with the same timestamp.

        Ordering by that timestamp alone is arbitrary, so recency has to come
        from insertion order. The first version ordered by the caller's session
        list, which prune builds newest-first, so the batch came out reversed and
        the oldest deletion was reported as the newest.
        """
        db = tmp_path / "cap6.db"
        with MemoryStore(db) as s:
            for i in range(6):
                s.add(f"mem-{i}", session_id=f"s{i}", role="user")
            s.prune(keep_sessions=1)
            rows = s.grave(limit=10)
            assert [r["session_id"] for r in rows] == ["s4", "s3", "s2", "s1", "s0"]


class TestRestore:
    def test_restores_a_session(self, store: MemoryStore) -> None:
        store.forget_session("s1")
        assert len(store) == 2
        assert store.restore(session_id="s1") == 1
        assert len(store) == 3
        assert store.graveyard_size() == 0

    def test_restored_memory_is_searchable_again(self, store: MemoryStore) -> None:
        store.forget_session("s1")
        assert store.search("部署目录").best() is None
        store.restore(session_id="s1")
        best = store.search("部署目录").best()
        assert best is not None
        assert "demo-app" in best.memory.content

    def test_restore_keeps_the_identity(self, store: MemoryStore) -> None:
        """Same id, same timestamps -- a restore is not a rewrite.

        If the id changed, every tag, ref and supersede link pointing at the old
        row would silently dangle.
        """
        original = next(m for m in store._by_id.values() if m.session_id == "s1")
        store.forget_session("s1")
        store.restore(memory_id=original.id)
        back = store._by_id[original.id]
        assert back.id == original.id
        assert back.created_at == original.created_at
        assert back.content == original.content
        assert back.role == original.role

    def test_restore_keeps_the_history(self, store: MemoryStore) -> None:
        """Weight and access count survive, so decayed-then-restored memory does
        not come back as if it had never been used."""
        target = next(m for m in store._by_id.values() if m.session_id == "s1")
        store.reinforce(target.id)
        store.reinforce(target.id)
        before = store._by_id[target.id]
        assert before.weight > 0.5

        store.forget_session("s1")
        store.restore(memory_id=target.id)
        after = store._by_id[target.id]
        assert after.weight == pytest.approx(before.weight)
        assert after.accesses == before.accesses

    def test_restore_keeps_tags(self, store: MemoryStore) -> None:
        store.add("scoped memory", session_id="s3", role="user", tags=["project:x"])
        target = next(m for m in store._by_id.values() if m.session_id == "s3")
        store.forget_session("s3")
        store.restore(session_id="s3")
        back = store._by_id[target.id]
        assert "project:x" in back.tags

    def test_restoring_twice_is_not_an_error(self, store: MemoryStore) -> None:
        store.forget_session("s1")
        assert store.restore(session_id="s1") == 1
        assert store.restore(session_id="s1") == 0
        assert len(store) == 3

    def test_restore_of_an_unknown_session_returns_zero(self, store: MemoryStore) -> None:
        assert store.restore(session_id="never-existed") == 0

    def test_requires_exactly_one_selector(self, store: MemoryStore) -> None:
        with pytest.raises(ValueError):
            store.restore()
        with pytest.raises(ValueError):
            store.restore(session_id="s1", memory_id="x")

    def test_redeleting_after_restore_keeps_one_grave_row(self, store: MemoryStore) -> None:
        store.forget_session("s1")
        store.restore(session_id="s1")
        store.forget_session("s1")
        assert store.graveyard_size() == 1

    def test_graveyard_survives_reopening(self, tmp_path: Path) -> None:
        path = tmp_path / "reopen.db"
        with MemoryStore(path) as s:
            s.add("will be deleted", session_id="s1", role="user")
            s.forget_session("s1")
        with MemoryStore(path) as s:
            assert s.graveyard_size() == 1
            assert s.restore(session_id="s1") == 1
            assert len(s) == 1


class TestCli:
    def test_grave_and_restore_round_trip(self, tmp_path: Path) -> None:
        db = tmp_path / "cli.db"
        with MemoryStore(db) as s:
            s.add("部署目录在 /opt/demo-app", session_id="s1", role="assistant")

        def run(*args: str) -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                [sys.executable, "-X", "utf8", "-m", "brain4agent", "--db", str(db), *args],
                capture_output=True,
                text=True,
                # Without this, text=True decodes with the platform's locale. On
                # a Windows runner that is cp1252, so the UTF-8 bytes of 部署目录
                # arrive as éƒ¨ç½² and every assertion about output fails. The
                # CLI writes UTF-8 regardless; the reader has to agree.
                encoding="utf-8",
                timeout=120,
            )

        assert run("forget", "s1").returncode == 0
        listed = run("grave")
        assert listed.returncode == 0
        assert "forget_session" in listed.stdout

        restored = run("restore", "--session", "s1")
        assert restored.returncode == 0
        assert "restored 1" in restored.stdout
        assert "部署目录" in run("search", "部署目录").stdout

    def test_restore_with_both_selectors_is_a_usage_error(self, tmp_path: Path) -> None:
        db = tmp_path / "cli2.db"
        with MemoryStore(db):
            pass
        result = subprocess.run(
            [
                sys.executable,
                "-X",
                "utf8",
                "-m",
                "brain4agent",
                "--db",
                str(db),
                "restore",
                "--session",
                "a",
                "--memory",
                "b",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=120,
        )
        assert result.returncode == 2

    def test_restoring_something_never_deleted_exits_nonzero(self, tmp_path: Path) -> None:
        db = tmp_path / "cli3.db"
        with MemoryStore(db):
            pass
        result = subprocess.run(
            [
                sys.executable,
                "-X",
                "utf8",
                "-m",
                "brain4agent",
                "--db",
                str(db),
                "restore",
                "--session",
                "nope",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=120,
        )
        assert result.returncode == 1
