"""Undoing a supersession: what it restores and what it deliberately does not.

A correction that cannot be taken back is a correction an agent will hesitate
to record. ``unsupersede`` restores the retrieval state; the inherited
vocabulary is a one-way merge and the last test pins that as a known limit
rather than a surprise (D-045).
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from brain4agent import MemoryStore


@pytest.fixture()
def store():
    with tempfile.TemporaryDirectory() as tmp, MemoryStore(Path(tmp) / "brain.db") as s:
        yield s


class TestUnsupersede:
    def test_undo_restores_the_old_memory(self, store: MemoryStore) -> None:
        old = store.add("test count is 131", session_id="old")
        new = store.add("count corrected to 134", session_id="new")
        assert store.supersede(old, new)
        assert store.search("count").best().session_id == "new"

        assert store.unsupersede(old)
        assert store.search("count").best().session_id == "old"
        assert store.memory(old).superseded_by is None

    def test_undo_changes_nothing_else(self, store: MemoryStore) -> None:
        """The replacement stays exactly where it was; only the link is gone."""
        old = store.add("test count is 131")
        new = store.add("count corrected to 134")
        store.supersede(old, new)
        before = store.memory(new)
        store.unsupersede(old)
        after = store.memory(new)
        assert after.content == before.content
        assert after.session_id == before.session_id

    def test_undo_twice_is_false_not_an_error(self, store: MemoryStore) -> None:
        old = store.add("a")
        new = store.add("b")
        store.supersede(old, new)
        assert store.unsupersede(old) is True
        assert store.unsupersede(old) is False

    def test_undo_unknown_id_is_false(self, store: MemoryStore) -> None:
        assert store.unsupersede("no-such-memory") is False

    def test_undo_a_never_superseded_memory_is_false(self, store: MemoryStore) -> None:
        plain = store.add("never was replaced")
        assert store.unsupersede(plain) is False

    def test_undo_middle_of_a_chain_leaves_the_rest_intact(self, store: MemoryStore) -> None:
        """A->B->C; undoing A->B makes A current again, C stays reachable from B."""
        a = store.add("count is 131", session_id="a")
        b = store.add("count is 134", session_id="b")
        c = store.add("count is 137", session_id="c")
        store.supersede(a, b)
        store.supersede(b, c)
        assert store.search("count").best().session_id == "c"

        store.unsupersede(a)
        assert store.memory(a).superseded_by is None
        assert store.memory(b).superseded_by == c, "undoing one link must not touch the next"
        # C is still current for anything that resolves through B.
        assert store._current(b) == c

    def test_undo_does_not_retract_inherited_terms(self, store: MemoryStore) -> None:
        """Pinned limit: term inheritance is one-way, and the test says so.

        Removing inherited terms would require knowing which ones were the
        replacement's own, and that was never recorded. Guessing could delete a
        word the replacement carried before the link existed. The surplus is
        harmless because ``superseded_by`` is cleared: the old memory answers for
        itself again, and the new one merely matches a few extra words.
        """
        old = store.add("main store is MySQL")
        new = store.add("migrated to PostgreSQL")
        store.supersede(old, new)
        store.unsupersede(old)
        # The old memory is current again, so it answers its own question.
        assert store.search("main store").best().memory.id == old
        # And the words it donated stay behind in the replacement's token column.
        tokens = store._db.execute("SELECT tokens FROM memories WHERE id = ?", (new,)).fetchone()[0]
        assert "mysql" in tokens.lower(), "term inheritance was supposed to be one-way"


class TestUnsupersedeThroughMcp:
    @staticmethod
    def _server():
        from brain4agent.mcp_server import Server

        return Server(Path(tempfile.mkdtemp()) / "mcp.db")

    def test_tool_is_listed(self) -> None:
        srv = self._server()
        out = srv.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
        names = {t["name"] for t in out["result"]["tools"]}
        assert "b4a_unsupersede" in names

    def test_roundtrip(self) -> None:
        import json

        srv = self._server()

        def call(name, args):
            res = srv.handle(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": name, "arguments": args},
                }
            )["result"]
            return res["isError"], res["content"][0]["text"]

        call("b4a_remember", {"content": "count is 131", "session_id": "old"})
        call("b4a_remember", {"content": "count is 134", "session_id": "new"})
        old = json.loads(call("b4a_session", {"session_id": "old"})[1])[0]["id"]
        new = json.loads(call("b4a_session", {"session_id": "new"})[1])[0]["id"]

        err, _ = call("b4a_supersede", {"old_id": old, "new_id": new})
        assert err is False
        err, text = call("b4a_unsupersede", {"old_id": old})
        assert err is False
        assert json.loads(text) == {"old_id": old, "superseded_by": None}

        recall = json.loads(call("b4a_recall", {"query": "count"})[1])
        assert recall["evidence"][0]["session_id"] == "old"

    def test_unknown_id_is_a_tool_error(self) -> None:
        srv = self._server()
        res = srv.handle(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "b4a_unsupersede", "arguments": {"old_id": "nope"}},
            }
        )["result"]
        assert res["isError"] is True

    def test_empty_id_is_a_tool_error(self) -> None:
        srv = self._server()
        res = srv.handle(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "b4a_unsupersede", "arguments": {"old_id": ""}},
            }
        )["result"]
        assert res["isError"] is True
