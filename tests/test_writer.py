"""Tests for the writer column: who wrote a memory.

One store is shared by several agents (SpikeBot 000, 007, ...), and a reader
needs to tell whose claim a memory is. The writer is the calling agent's own
name -- a plain column, not a tag, because agent names contain a space and tags
forbid that.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from brain4agent import MemoryStore
from brain4agent.cli import main
from brain4agent.extract import ExtractedMemory, ExtractionResult
from brain4agent.mcp_server import Server

WRITER = "SpikeBot 007(OpenDesign-LOCAL)"


@pytest.fixture()
def store(tmp_path: Path) -> MemoryStore:
    with MemoryStore(tmp_path / "w.db") as s:
        yield s


class TestStoreWriter:
    def test_writer_round_trips(self, store: MemoryStore) -> None:
        mid = store.add("deploy target is 192.0.2.10", writer=WRITER)
        mem = store.memory(mid)
        assert mem is not None
        assert mem.writer == WRITER

    def test_writer_defaults_to_empty(self, store: MemoryStore) -> None:
        mid = store.add("no writer given")
        mem = store.memory(mid)
        assert mem is not None
        assert mem.writer == ""

    def test_writer_with_spaces_is_accepted(self, store: MemoryStore) -> None:
        """Agent names carry a space; tags would reject that, the column must not."""
        mid = store.add("spaced writer", writer="SpikeBot 000(CodeWhale-LOCAL)")
        mem = store.memory(mid)
        assert mem is not None
        assert mem.writer == "SpikeBot 000(CodeWhale-LOCAL)"

    def test_writer_is_stripped(self, store: MemoryStore) -> None:
        mid = store.add("padded writer", writer="  SpikeBot 000  ")
        mem = store.memory(mid)
        assert mem is not None
        assert mem.writer == "SpikeBot 000"

    def test_writer_not_folded_into_tags(self, store: MemoryStore) -> None:
        mid = store.add("writer is its own column", writer=WRITER, tags=["scope:code"])
        mem = store.memory(mid)
        assert mem is not None
        assert mem.tags == ("scope:code",)

    def test_writer_persists_across_reopen(self, tmp_path: Path) -> None:
        path = tmp_path / "persist.db"
        with MemoryStore(path) as s:
            mid = s.add("durable writer", writer=WRITER)
        with MemoryStore(path) as s:
            mem = s.memory(mid)
            assert mem is not None
            assert mem.writer == WRITER

    def test_remember_passes_writer_with_no_extractor(self, store: MemoryStore) -> None:
        ids = store.remember("no extractor", extractor=None, writer=WRITER)
        assert len(ids) == 1
        mem = store.memory(ids[0])
        assert mem is not None
        assert mem.writer == WRITER

    def test_remember_passes_writer_through_distillation(self, store: MemoryStore) -> None:
        class FakeExtractor:
            def extract(self, text: str, **kwargs: object) -> ExtractionResult:
                return ExtractionResult((ExtractedMemory("fact", "distilled fact"),), ok=True)

        ids = store.remember("raw turn", extractor=FakeExtractor(), writer=WRITER)
        assert len(ids) == 1
        mem = store.memory(ids[0])
        assert mem is not None
        assert mem.writer == WRITER

    def test_add_exchange_passes_writer(self, store: MemoryStore) -> None:
        sid = store.add_exchange(user="q", assistant="a", writer=WRITER)
        turns = store.session(sid)
        assert [t.writer for t in turns] == [WRITER, WRITER]


class TestWriterSurvivesDeletion:
    def test_restore_keeps_writer(self, store: MemoryStore) -> None:
        mid = store.add("will be deleted", session_id="s1", writer=WRITER)
        store.forget_session("s1")
        assert store.grave()[0]["writer"] == WRITER
        store.restore(memory_id=mid)
        mem = store.memory(mid)
        assert mem is not None
        assert mem.writer == WRITER

    def test_graveyard_row_carries_writer(self, store: MemoryStore) -> None:
        store.add("archived with writer", session_id="s2", writer=WRITER)
        store.forget_session("s2")
        rows = store.grave()
        assert rows[0]["writer"] == WRITER


class TestWriterMigration:
    def test_old_database_gains_writer_column(self, tmp_path: Path) -> None:
        db = tmp_path / "old.db"
        conn = sqlite3.connect(db)
        conn.executescript(
            """
            CREATE TABLE memories (
                id TEXT PRIMARY KEY, session_id TEXT NOT NULL, role TEXT NOT NULL,
                content TEXT NOT NULL, created_at TEXT NOT NULL,
                tokens TEXT NOT NULL DEFAULT ''
            );
            """
        )
        conn.execute("INSERT INTO memories VALUES ('x','s','user','old memory','2026-01-01','old')")
        conn.commit()
        conn.close()

        with MemoryStore(db) as s:
            mem = s.memory("x")
            assert mem is not None
            assert mem.writer == ""
            mid = s.add("new memory", writer=WRITER)
            assert s.memory(mid).writer == WRITER  # type: ignore[union-attr]

    def test_old_graveyard_gains_writer_column(self, tmp_path: Path) -> None:
        db = tmp_path / "oldgrave.db"
        conn = sqlite3.connect(db)
        conn.executescript(
            """
            CREATE TABLE memories (
                id TEXT PRIMARY KEY, session_id TEXT NOT NULL, role TEXT NOT NULL,
                content TEXT NOT NULL, created_at TEXT NOT NULL,
                tokens TEXT NOT NULL DEFAULT ''
            );
            CREATE TABLE graveyard (
                seq INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT NOT NULL UNIQUE,
                session_id TEXT NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL,
                created_at TEXT NOT NULL, tokens TEXT NOT NULL DEFAULT '',
                kind TEXT NOT NULL DEFAULT 'raw', importance REAL NOT NULL DEFAULT 0.5,
                entities TEXT NOT NULL DEFAULT '', source_text TEXT,
                tags TEXT NOT NULL DEFAULT '', superseded_by TEXT,
                refs TEXT NOT NULL DEFAULT '', fingerprint INTEGER NOT NULL DEFAULT 0,
                accesses INTEGER NOT NULL DEFAULT 0, weight REAL NOT NULL DEFAULT 0.5,
                valid_from TEXT NOT NULL DEFAULT '', valid_to TEXT,
                known_from TEXT NOT NULL DEFAULT '', known_to TEXT,
                deleted_at TEXT NOT NULL, reason TEXT NOT NULL
            );
            """
        )
        conn.commit()
        conn.close()

        with MemoryStore(db) as s:
            assert s.graveyard_size() == 0
            mid = s.add("delete me", session_id="s1", writer=WRITER)
            s.forget_session("s1")
            assert s.grave()[0]["writer"] == WRITER
            assert s.restore(memory_id=mid) == 1
            assert s.memory(mid).writer == WRITER  # type: ignore[union-attr]


class TestCliWriter:
    def test_add_accepts_writer(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        db = tmp_path / "cli.db"
        assert main(["--db", str(db), "add", "cli memory", "--writer", WRITER]) == 0
        capsys.readouterr()
        with MemoryStore(db) as s:
            mem = next(iter(s._by_id.values()))
            assert mem.writer == WRITER

    def test_remember_accepts_writer(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("BRAIN4AGENT_LLM_KEY", raising=False)
        db = tmp_path / "cli.db"
        assert main(["--db", str(db), "remember", "cli remember", "--writer", WRITER]) == 0
        capsys.readouterr()
        with MemoryStore(db) as s:
            mem = next(iter(s._by_id.values()))
            assert mem.writer == WRITER

    def test_exchange_accepts_writer(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        db = tmp_path / "cli.db"
        assert main(["--db", str(db), "exchange", "q", "a", "--writer", WRITER]) == 0
        capsys.readouterr()
        with MemoryStore(db) as s:
            assert all(m.writer == WRITER for m in s._by_id.values())


class TestMcpWriter:
    @staticmethod
    def call(server: Server, name: str, arguments: dict) -> dict:
        reply = server.handle(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            }
        )
        assert reply is not None
        return reply

    @staticmethod
    def text_of(reply: dict) -> str:
        return reply["result"]["content"][0]["text"]

    def test_remember_stores_writer(self, tmp_path: Path) -> None:
        server = Server(tmp_path / "mcp.db")
        out = self.call(server, "b4a_remember", {"content": "mcp memory", "writer": WRITER})
        assert out["result"]["isError"] is False
        assert f"by {WRITER}" in self.text_of(out)
        sid = self.text_of(out).split()[-1]
        assert server.store.session(sid)[0].writer == WRITER

    def test_writer_schema_describes_default(self, tmp_path: Path) -> None:
        server = Server(tmp_path / "mcp.db")
        tools = server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"][
            "tools"
        ]
        remember = next(t for t in tools if t["name"] == "b4a_remember")
        props = remember["inputSchema"]["properties"]
        assert "writer" in props
        assert "own name" in props["writer"]["description"]

    def test_mcp_env_default_writer(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("BRAIN4AGENT_WRITER", WRITER)
        server = Server(tmp_path / "mcp.db")
        out = self.call(server, "b4a_remember", {"content": "environment writer"})
        sid = self.text_of(out).split()[-1]
        assert server.store.session(sid)[0].writer == WRITER

    def test_explicit_writer_overrides_env(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("BRAIN4AGENT_WRITER", "default-agent")
        server = Server(tmp_path / "mcp.db")
        out = self.call(server, "b4a_remember", {"content": "override", "writer": WRITER})
        sid = self.text_of(out).split()[-1]
        assert server.store.session(sid)[0].writer == WRITER

    def test_recall_and_session_report_writer(self, tmp_path: Path) -> None:
        server = Server(tmp_path / "mcp.db")
        out = self.call(server, "b4a_remember", {"content": "recall writer", "writer": WRITER})
        sid = self.text_of(out).split()[-1]
        recall = self.call(server, "b4a_recall", {"query": "recall writer"})
        row = json.loads(self.text_of(recall))["evidence"][0]
        assert row["writer"] == WRITER
        turns = json.loads(self.text_of(self.call(server, "b4a_session", {"session_id": sid})))
        assert turns[0]["writer"] == WRITER

    def test_recall_filters_by_writer(self, tmp_path: Path) -> None:
        server = Server(tmp_path / "mcp.db")
        self.call(server, "b4a_remember", {"content": "shared topic", "writer": WRITER})
        self.call(server, "b4a_remember", {"content": "shared topic", "writer": "other-agent"})
        self.call(server, "b4a_remember", {"content": "shared topic"})
        out = self.call(server, "b4a_recall", {"query": "shared topic", "writers": [WRITER]})
        rows = json.loads(self.text_of(out))["evidence"]
        assert rows and all(r["writer"] == WRITER for r in rows)

    def test_stats_lists_writer_counts(self, tmp_path: Path) -> None:
        server = Server(tmp_path / "mcp.db")
        self.call(server, "b4a_remember", {"content": "a", "writer": WRITER})
        self.call(server, "b4a_remember", {"content": "b", "writer": WRITER})
        self.call(server, "b4a_remember", {"content": "c"})
        out = self.text_of(self.call(server, "b4a_stats", {}))
        assert f"{WRITER}=2" in out
        assert "(unnamed)=1" in out

    def test_recall_writers_schema(self, tmp_path: Path) -> None:
        server = Server(tmp_path / "mcp.db")
        tools = server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"][
            "tools"
        ]
        recall = next(t for t in tools if t["name"] == "b4a_recall")
        assert "writers" in recall["inputSchema"]["properties"]


class TestWriterFilter:
    def test_writers_filter_keeps_only_named_agent(self, store: MemoryStore) -> None:
        store.add("redis cache policy", writer=WRITER)
        store.add("redis cache policy", writer="other-agent")
        hits = store.search("redis", writers=[WRITER])
        assert [e.memory.writer for e in hits.evidence] == [WRITER]

    def test_writers_filter_excludes_unnamed(self, store: MemoryStore) -> None:
        store.add("redis cache policy")
        assert store.search("redis", writers=[WRITER]).evidence == []

    def test_no_writers_argument_searches_everything(self, store: MemoryStore) -> None:
        store.add("redis cache policy", writer=WRITER)
        store.add("redis cache policy")
        assert len(store.search("redis").evidence) == 2

    def test_writers_filter_applies_to_refs_expansion(self, store: MemoryStore) -> None:
        ref = store.add("redis depends on auth", writer="other-agent")
        rel = store.add("auth service depends on redis", writer=WRITER)
        store.link(rel, [ref])
        hits = store.search("auth service", top_k=1, writers=[WRITER], expand_refs=True)
        assert [e.memory.writer for e in hits.evidence] == [WRITER]

    def test_writer_counts_sorted_and_keeps_empty(self, store: MemoryStore) -> None:
        store.add("a", writer=WRITER)
        store.add("b", writer=WRITER)
        store.add("c", writer="other-agent")
        store.add("d")
        assert store.writer_counts() == {WRITER: 2, "": 1, "other-agent": 1}

    def test_writer_counts_empty_store(self, store: MemoryStore) -> None:
        assert store.writer_counts() == {}

    def test_cli_search_filters_by_writer(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        db = tmp_path / "cli.db"
        with MemoryStore(db) as s:
            s.add("deploy target is 192.0.2.10", session_id="a", writer=WRITER)
            s.add("deploy target is 198.51.100.7", session_id="b", writer="other-agent")
        capsys.readouterr()
        assert main(["--db", str(db), "search", "deploy", "--writer", WRITER]) == 0
        out = capsys.readouterr().out
        assert "192.0.2.10" in out
        assert "198.51.100.7" not in out
        assert f"writer={WRITER}" in out

    def test_cli_stats_lists_writers(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        db = tmp_path / "cli.db"
        with MemoryStore(db) as s:
            s.add("a", writer=WRITER)
        capsys.readouterr()
        assert main(["--db", str(db), "stats"]) == 0
        assert f"{WRITER}=1" in capsys.readouterr().out
