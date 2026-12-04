"""Tests for duplicate grouping: the cross-session aggregation that needs no model.

The behaviour pinned here is the one that decided the shape of the feature: on a
real store, grouping on normalised text finds 1013 of 2999 rows and a SimHash
similarity pass finds 36 more, so the product surface groups exactly and never
merges. Each test below fails if the implementation drifts back toward merging,
toward similarity, or toward counting a replaced memory as a duplicate.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from brain4agent.mcp_server import Server
from brain4agent.store import MemoryStore

pytestmark = pytest.mark.usefixtures("_clear_reinforce")


@pytest.fixture()
def _clear_reinforce(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reinforcement off, so a weight never confuses the grouping under test."""
    monkeypatch.delenv("BRAIN4AGENT_REINFORCE", raising=False)


@pytest.fixture()
def store(tmp_path: Path) -> MemoryStore:
    with MemoryStore(tmp_path / "brain.db") as s:
        yield s


class TestGrouping:
    def test_the_same_text_in_two_sessions_is_one_group(self, store: MemoryStore) -> None:
        """The live store's dominant pattern: one line, many single-turn sessions."""
        store.add("待修：会话标题始终为 new session", session_id="s1")
        store.add("待修：会话标题始终为 new session", session_id="s2")
        store.add("完全无关的内容", session_id="s3")

        groups = store.duplicate_groups()
        assert len(groups) == 1
        assert len(groups[0]) == 2
        assert {m.session_id for m in groups[0]} == {"s1", "s2"}

    def test_case_and_whitespace_do_not_split_a_group(self, store: MemoryStore) -> None:
        """Normalisation is the grouping key; otherwise near-identical rows escape."""
        store.add("Retry  with   backoff", session_id="s1")
        store.add("retry with backoff", session_id="s2")

        groups = store.duplicate_groups()
        assert len(groups) == 1 and len(groups[0]) == 2

    def test_nothing_is_merged_or_deleted(self, store: MemoryStore) -> None:
        """Reporting must not touch the rows: merging is irreversible (D-028)."""
        for sid in ("s1", "s2", "s3"):
            store.add("same statement", session_id=sid)

        groups = store.duplicate_groups()
        assert len(store) == 3
        assert len(store.session("s1")) == 1
        assert sum(len(g) for g in groups) == 3

    def test_a_superseded_copy_is_not_a_duplicate(self, store: MemoryStore) -> None:
        """A replacement resembling what it replaced is the intended outcome."""
        old = store.add("port is 8080", session_id="s1")
        new = store.add("port is 9090", session_id="s2")
        assert store.supersede(old, new) is True
        # A verbatim copy of the replaced statement, still current.
        store.add("port is 8080", session_id="s3")

        groups = store.duplicate_groups()
        # The superseded row does not pair up with the verbatim copy: that copy is
        # now the only current statement, so there is no group at all.
        assert groups == []

    def test_min_size_excludes_singletons(self, store: MemoryStore) -> None:
        store.add("unique", session_id="s1")
        store.add("repeated", session_id="s2")
        store.add("repeated", session_id="s3")

        assert len(store.duplicate_groups(min_size=3)) == 0
        assert len(store.duplicate_groups(min_size=2)) == 1

    def test_groups_are_ordered_largest_first_then_by_write_order(self, store: MemoryStore) -> None:
        """Insertion order, not id: the same store must order the same twice."""
        store.add("two copies", session_id="s1")
        store.add("three copies", session_id="s2")
        store.add("two copies", session_id="s3")
        store.add("three copies", session_id="s4")
        store.add("three copies", session_id="s5")

        groups = store.duplicate_groups()
        assert [len(g) for g in groups] == [3, 2]
        assert groups[1][0].session_id == "s1"

    def test_empty_content_never_groups(self, store: MemoryStore) -> None:
        """add() rejects empty text, so a group of blank rows cannot arise."""
        with pytest.raises(ValueError):
            store.add("   ")


class TestCli:
    def test_duplicates_prints_groups(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from brain4agent.cli import main

        db = tmp_path / "brain.db"
        for sid in ("s1", "s2"):
            main(["--db", str(db), "add", "重复的内容", "--session", sid])
        main(["--db", str(db), "add", "只出现一次", "--session", "s3"])
        capsys.readouterr()

        assert main(["--db", str(db), "duplicates"]) == 0
        out = capsys.readouterr().out
        assert "1 groups, 2 memories duplicated" in out
        assert "2 sessions" in out
        assert "只出现一次" not in out

    def test_duplicates_on_a_clean_store_says_zero(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from brain4agent.cli import main

        db = tmp_path / "brain.db"
        main(["--db", str(db), "add", "one", "--session", "s1"])
        capsys.readouterr()

        assert main(["--db", str(db), "duplicates"]) == 0
        assert "0 groups" in capsys.readouterr().out


class TestMcp:
    def test_duplicates_tool_returns_groups(self, tmp_path: Path) -> None:
        server = Server(tmp_path / "brain.db")
        for sid in ("s1", "s2"):
            server.store.add("same line", session_id=sid)
        server.store.add("different line", session_id="s3")

        reply = server.handle(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "b4a_duplicates", "arguments": {}},
            }
        )
        assert reply is not None
        payload = json.loads(reply["result"]["content"][0]["text"])
        assert payload["groups"] == 1
        assert payload["memories_duplicated"] == 2
        assert payload["duplicates"][0]["count"] == 2
        assert payload["duplicates"][0]["sessions"] == 2
        assert payload["duplicates"][0]["content"] == "same line"

    def test_limit_truncates_but_counts_everything(self, tmp_path: Path) -> None:
        server = Server(tmp_path / "brain.db")
        for i in range(3):
            for copy in range(2):
                server.store.add(f"statement {i}", session_id=f"s{i}-{copy}")

        reply = server.handle(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "b4a_duplicates", "arguments": {"limit": 1}},
            }
        )
        assert reply is not None
        payload = json.loads(reply["result"]["content"][0]["text"])
        assert payload["groups"] == 3
        assert payload["shown"] == 1
        assert payload["truncated"] is True

    def test_min_size_below_two_is_a_tool_error(self, tmp_path: Path) -> None:
        server = Server(tmp_path / "brain.db")
        reply = server.handle(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "b4a_duplicates", "arguments": {"min_size": 1}},
            }
        )
        assert reply is not None
        assert reply["result"]["isError"] is True
        assert "min_size" in reply["result"]["content"][0]["text"]
