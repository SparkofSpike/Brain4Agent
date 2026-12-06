"""The compaction hint must fire on wasted space and stay quiet otherwise.

This is a suggestion, not an action: the store says bytes are being wasted and
the caller decides. It is the same split as `corpus_missing` -- evidence in the
result, verdict with whoever asked.

The signal is measured, and getting it wrong is the interesting part. See
`COMPACT_HINT_MIN_RATIO` in store.py for the numbers behind the thresholds.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from brain4agent.mcp_server import Server
from brain4agent.store import (
    COMPACT_HINT_MIN_BYTES,
    COMPACT_HINT_MIN_RATIO,
    MemoryStore,
)


def fill(store: MemoryStore, rows: int) -> None:
    for i in range(rows):
        store.add(f"记忆 {i} " + "x" * 150, session_id=f"s{i}", role="user")


class TestSignal:
    def test_fresh_store_has_no_hint(self, tmp_path: Path) -> None:
        with MemoryStore(tmp_path / "f.db") as s:
            assert s.compaction_hint() is None

    def test_writes_alone_leave_the_freelist_empty(self, tmp_path: Path) -> None:
        """The property the ratio threshold rests on, asserted directly.

        Thresholding the ratio is only sound if a store that never deleted has
        nothing on the freelist. Without this the ratio check could be set to
        zero -- firing on every healthy store -- and the suite would stay green,
        as an earlier sabotage of exactly that showed.
        """
        with MemoryStore(tmp_path / "fw.db") as s:
            fill(s, 600)
            free = s._db.execute("PRAGMA freelist_count").fetchone()[0]
            assert free == 0, f"a never-deleted store has {free} free pages"

    def test_writes_alone_never_produce_a_hint(self, tmp_path: Path) -> None:
        """The false positive that rules out using the WAL as the signal.

        A store that has never deleted anything reaches 4.1 MB of WAL after a
        few hundred writes, because wal_autocheckpoint bounds it there. A hint
        keyed on WAL size would fire on every healthy store.
        """
        with MemoryStore(tmp_path / "w.db") as s:
            fill(s, 600)
            assert s.disk_bytes()["wal"] > 1_000_000, "expected a large WAL to exist"
            assert s.compaction_hint() is None

    def test_a_large_prune_produces_a_hint(self, tmp_path: Path) -> None:
        with MemoryStore(tmp_path / "p.db") as s:
            fill(s, 1000)
            s.prune(keep_sessions=50)
            hint = s.compaction_hint()
            assert hint is not None
            assert hint["free_bytes"] > 0
            assert hint["free_ratio"] >= COMPACT_HINT_MIN_RATIO

    def test_hint_carries_a_usable_sentence(self, tmp_path: Path) -> None:
        with MemoryStore(tmp_path / "s.db") as s:
            fill(s, 1000)
            s.prune(keep_sessions=50)
            hint = s.compaction_hint()
            assert hint is not None
            text = hint["suggestion"]
            assert "compact" in text
            assert "b4a_compact" in text
            assert f"{hint['free_bytes']:,}" in text

    def test_compacting_clears_the_hint(self, tmp_path: Path) -> None:
        with MemoryStore(tmp_path / "c.db") as s:
            fill(s, 1000)
            s.prune(keep_sessions=50)
            assert s.compaction_hint() is not None
            s.compact()
            assert s.compaction_hint() is None

    def test_a_tiny_store_stays_quiet_whatever_the_ratio(self, tmp_path: Path) -> None:
        """The byte floor, tested directly rather than through a lucky ratio.

        A small store's freelist ratio is not reliably high -- SQLite reuses the
        pages it frees, so deleting most of a 20-row store can leave only 4 of
        18 pages free. Rather than hunt for a size that happens to produce a big
        ratio, this asserts the floor itself: whatever the ratio, a store below
        COMPACT_HINT_MIN_BYTES of free pages gets no hint.
        """
        with MemoryStore(tmp_path / "t.db") as s:
            fill(s, 20)
            s.prune(keep_sessions=2)
            free = s._db.execute("PRAGMA freelist_count").fetchone()[0]
            size = s._db.execute("PRAGMA page_size").fetchone()[0]
            assert free * size < COMPACT_HINT_MIN_BYTES, "fixture is not small enough"
            assert s.compaction_hint() is None


class TestThresholds:
    def test_just_under_the_ratio_is_silent(self, tmp_path: Path) -> None:
        with MemoryStore(tmp_path / "r.db") as s:
            fill(s, 1000)
            s.prune(keep_sessions=700)  # deletes 30%, keeps ratio below 30%
            hint = s.compaction_hint()
            pages = s._db.execute("PRAGMA page_count").fetchone()[0]
            free = s._db.execute("PRAGMA freelist_count").fetchone()[0]
            if free / pages < COMPACT_HINT_MIN_RATIO:
                assert hint is None, (free, pages, hint)

    def test_just_over_the_ratio_fires(self, tmp_path: Path) -> None:
        with MemoryStore(tmp_path / "r2.db") as s:
            fill(s, 1000)
            s.prune(keep_sessions=300)  # deletes 70%
            pages = s._db.execute("PRAGMA page_count").fetchone()[0]
            free = s._db.execute("PRAGMA freelist_count").fetchone()[0]
            size = s._db.execute("PRAGMA page_size").fetchone()[0]
            assert free / pages > COMPACT_HINT_MIN_RATIO
            assert free * size > COMPACT_HINT_MIN_BYTES
            assert s.compaction_hint() is not None


class TestSurfaces:
    def test_cli_stats_prints_the_hint(self, tmp_path: Path) -> None:
        db = tmp_path / "cli.db"
        with MemoryStore(db) as s:
            fill(s, 1000)
            s.prune(keep_sessions=50)
        result = subprocess.run(
            [sys.executable, "-X", "utf8", "-m", "brain4agent", "--db", str(db), "stats"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=120,
        )
        assert result.returncode == 0
        assert "compact" in result.stdout

    def test_cli_stats_is_quiet_on_a_healthy_store(self, tmp_path: Path) -> None:
        db = tmp_path / "cli2.db"
        with MemoryStore(db) as s:
            fill(s, 300)
        result = subprocess.run(
            [sys.executable, "-X", "utf8", "-m", "brain4agent", "--db", str(db), "stats"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=120,
        )
        assert "compact" not in result.stdout

    def test_mcp_stats_mentions_it(self, tmp_path: Path) -> None:
        db = tmp_path / "m.db"
        with MemoryStore(db) as s:
            fill(s, 1000)
            s.prune(keep_sessions=50)
        server = Server(db)
        out = server.handle(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "b4a_stats", "arguments": {}},
            }
        )
        assert "compact" in out["result"]["content"][0]["text"]

    def test_mcp_recall_attaches_it_as_a_separate_key(self, tmp_path: Path) -> None:
        db = tmp_path / "m2.db"
        with MemoryStore(db) as s:
            fill(s, 1000)
            s.prune(keep_sessions=50)
        server = Server(db)
        out = server.handle(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "b4a_recall", "arguments": {"query": "记忆", "top_k": 1}},
            }
        )
        payload = json.loads(out["result"]["content"][0]["text"])
        assert "compaction" in payload
        assert payload["compaction"]["free_bytes"] > 0
        # The hint must not disturb what the caller already reads.
        assert payload["found"] is True
        assert payload["evidence"]

    def test_mcp_recall_on_a_healthy_store_has_no_key(self, tmp_path: Path) -> None:
        db = tmp_path / "m3.db"
        with MemoryStore(db) as s:
            fill(s, 300)
        server = Server(db)
        out = server.handle(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "b4a_recall", "arguments": {"query": "记忆"}},
            }
        )
        payload = json.loads(out["result"]["content"][0]["text"])
        assert "compaction" not in payload

    def test_the_hint_does_not_change_the_search_results(self, tmp_path: Path) -> None:
        """A suggestion must not reorder, resize or rescore anything.

        Compares the same query against the same store with the hint on and off,
        rather than against a second store -- two corpora have different idf, so
        their BM25 scores are not comparable and an assertion between them would
        be measuring the fixture, not the hint.
        """
        db = tmp_path / "same.db"
        with MemoryStore(db) as s:
            fill(s, 1000)
            s.add("alpha needle", session_id="keep1", role="user")
            s.prune(keep_sessions=51)  # keeps the 50 newest plus keep1
            assert s.compaction_hint() is not None, "fixture must need compaction"

            with_hint = s.search("alpha needle", top_k=5)
            ids_with = [e.memory.id for e in with_hint.evidence]
            scores_with = [e.score for e in with_hint.evidence]

            # Remove the waste, which turns the hint off, and repeat.
            s.compact()
            assert s.compaction_hint() is None
            without = s.search("alpha needle", top_k=5)
            ids_without = [e.memory.id for e in without.evidence]
            scores_without = [e.score for e in without.evidence]

        assert ids_with == ids_without
        assert scores_with == pytest.approx(scores_without)
