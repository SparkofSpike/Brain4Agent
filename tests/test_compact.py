"""Compaction must actually return bytes, and must not break what it compacts.

The gap this closes was recorded in D-061: the graveyard is capped, but nothing
gave the freed pages back. Measured before writing a line of it -- 300 rows
pruned to 5 left 4,415,040 bytes on disk, of which 4,128,272 were the WAL, and
`VACUUM` alone changed the total by zero.

Every test here measures the file. A test that only asserts a return code would
pass on an implementation that reports numbers and deletes nothing, which is
exactly what the reverse check at the bottom exists to rule out.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from brain4agent.mcp_server import Server
from brain4agent.store import MemoryStore


def build_pruned(db: Path, rows: int = 300, keep: int = 5) -> None:
    """Write a store, then prune most of it away -- the state compaction is for."""
    with MemoryStore(db) as s:
        for i in range(rows):
            s.add(f"记忆 {i} " + "x" * 200, session_id=f"s{i}", role="user")
        s.prune(keep_sessions=keep)


def total_bytes(db: Path) -> int:
    return sum(
        os.path.getsize(str(db) + suffix)
        for suffix in ("", "-wal", "-shm")
        if os.path.exists(str(db) + suffix)
    )


class TestDiskBytes:
    def test_reports_three_files_and_a_total(self, tmp_path: Path) -> None:
        db = tmp_path / "d.db"
        with MemoryStore(db) as s:
            s.add("a", session_id="s1", role="user")
            parts = s.disk_bytes()
        assert set(parts) == {"main", "wal", "shm", "total"}
        assert parts["total"] == parts["main"] + parts["wal"] + parts["shm"]
        assert parts["main"] > 0

    def test_wal_is_counted(self, tmp_path: Path) -> None:
        """A size that reads only the main file understates the cost.

        Measured on a pruned store: 245,760 bytes of main file against 4,128,272
        of WAL. The total has to include it or the number is a lie.
        """
        db = tmp_path / "w.db"
        with MemoryStore(db) as s:
            for i in range(120):
                s.add(f"mem {i} " + "y" * 300, session_id=f"s{i}", role="user")
            s.prune(keep_sessions=3)
            parts = s.disk_bytes()
            assert parts["wal"] > 0, parts
            assert parts["total"] > parts["main"]


class TestCompact:
    def test_it_actually_shrinks_the_files(self, tmp_path: Path) -> None:
        db = tmp_path / "c.db"
        build_pruned(db)
        before = total_bytes(db)
        with MemoryStore(db) as s:
            result = s.compact()
        after = total_bytes(db)
        assert after < before, f"{before} -> {after}, nothing was reclaimed"
        assert result["reclaimed"] == before - after

    def test_it_truncates_the_wal(self, tmp_path: Path) -> None:
        """VACUUM alone leaves everything in the log; the checkpoint is the half
        that makes compaction visible on disk.

        Built inside one open store: closing it checkpoints the WAL, so a store
        reopened on disk starts with wal == 0 and would not exercise this.
        """
        db = tmp_path / "w2.db"
        with MemoryStore(db) as s:
            for i in range(120):
                s.add(f"mem-{i} " + "y" * 300, session_id=f"s{i}", role="user")
            s.prune(keep_sessions=3)
            assert s.disk_bytes()["wal"] > 0, s.disk_bytes()
            s.compact()
            assert s.disk_bytes()["wal"] == 0

    def test_dry_run_reports_without_touching_anything(self, tmp_path: Path) -> None:
        db = tmp_path / "dry.db"
        build_pruned(db)
        before = total_bytes(db)
        with MemoryStore(db) as s:
            result = s.compact(dry_run=True)
        assert total_bytes(db) == before, "dry run changed the file"
        assert result["reclaimed"] == 0

    def test_data_survives(self, tmp_path: Path) -> None:
        db = tmp_path / "keep.db"
        build_pruned(db)
        with MemoryStore(db) as s:
            live_before = len(s)
            grave_before = s.graveyard_size()
            s.compact()
            assert len(s) == live_before
            assert s.graveyard_size() == grave_before
            assert s.search("记忆").best() is not None

    def test_restore_still_works_after_compaction(self, tmp_path: Path) -> None:
        """The archive is the reason deletion is reversible; compacting must not
        quietly break the undo it exists for."""
        db = tmp_path / "rest.db"
        build_pruned(db)
        with MemoryStore(db) as s:
            assert any(g["session_id"] == "s10" for g in s.grave(limit=1000))
            s.compact()
            assert s.restore(session_id="s10") == 1
            assert any(m.session_id == "s10" for m in s._by_id.values())

    def test_refuses_inside_a_transaction(self, tmp_path: Path) -> None:
        """SQLite cannot VACUUM inside one, and committing a stranger's pending
        write to get around that would be worse than refusing."""
        db = tmp_path / "tx.db"
        with MemoryStore(db) as s:
            s.add("a", session_id="s1", role="user")
            s._db.execute("BEGIN")
            s._db.execute(
                "INSERT INTO memories (id, session_id, role, content, created_at,"
                " tokens, valid_from, known_from)"
                " VALUES ('t','t','user','x','2026-01-01','','2026-01-01','2026-01-01')"
            )
            with pytest.raises(RuntimeError):
                s.compact()
            s._db.rollback()

    def test_compacting_twice_is_stable(self, tmp_path: Path) -> None:
        db = tmp_path / "twice.db"
        build_pruned(db)
        with MemoryStore(db) as s:
            s.compact()
            second = s.compact()
        assert second["reclaimed"] >= 0
        assert second["reclaimed"] < 100_000, "a second pass should find little left"


class TestCli:
    def test_dry_run_prints_and_changes_nothing(self, tmp_path: Path) -> None:
        db = tmp_path / "cli.db"
        build_pruned(db)
        before = total_bytes(db)
        result = subprocess.run(
            [sys.executable, "-X", "utf8", "-m", "brain4agent", "--db", str(db), "compact"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=120,
        )
        assert result.returncode == 0
        assert "dry run" in result.stdout
        assert total_bytes(db) == before

    def test_apply_reclaims_and_says_how_much(self, tmp_path: Path) -> None:
        db = tmp_path / "cli2.db"
        build_pruned(db)
        before = total_bytes(db)
        result = subprocess.run(
            [
                sys.executable,
                "-X",
                "utf8",
                "-m",
                "brain4agent",
                "--db",
                str(db),
                "compact",
                "--apply",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=120,
        )
        assert result.returncode == 0
        assert "reclaimed" in result.stdout
        assert total_bytes(db) < before


class TestMcp:
    def test_dry_run_by_default(self, tmp_path: Path) -> None:
        db = tmp_path / "m.db"
        build_pruned(db)
        # Measure after the server opens the file: opening creates the WAL and
        # shm files, so a before taken earlier is not the state under test.
        server = Server(db)
        before = total_bytes(db)
        out = server.handle(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "b4a_compact", "arguments": {}},
            }
        )
        payload = json.loads(out["result"]["content"][0]["text"])
        assert payload["applied"] is False
        assert payload["reclaimed"] == 0
        assert total_bytes(db) == before

    def test_apply_true_compacts(self, tmp_path: Path) -> None:
        db = tmp_path / "m2.db"
        build_pruned(db)
        server = Server(db)
        before = total_bytes(db)
        out = server.handle(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "b4a_compact", "arguments": {"apply": True}},
            }
        )
        payload = json.loads(out["result"]["content"][0]["text"])
        assert payload["applied"] is True
        assert payload["reclaimed"] > 0
        assert total_bytes(db) < before
