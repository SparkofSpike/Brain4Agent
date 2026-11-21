"""Tests for the MCP stdio server.

Exercised through ``Server.handle`` rather than a subprocess: the protocol
surface is the dispatcher, and a subprocess would only add start-up cost to
every assertion. The wire format is covered by one end-to-end test that runs the
real process.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from brain4agent.mcp_server import PROTOCOL_VERSION, Server


@pytest.fixture()
def server(tmp_path: Path) -> Server:
    return Server(tmp_path / "brain.db")


def rpc(msg_id: int, method: str, params: dict | None = None) -> dict:
    return {"jsonrpc": "2.0", "id": msg_id, "method": method, "params": params or {}}


def call(server: Server, name: str, arguments: dict, msg_id: int = 2) -> dict:
    out = server.handle(rpc(msg_id, "tools/call", {"name": name, "arguments": arguments}))
    assert out is not None
    return out


def text_of(reply: dict) -> str:
    return reply["result"]["content"][0]["text"]


class TestHandshake:
    def test_initialize(self, server: Server) -> None:
        out = server.handle(rpc(1, "initialize"))
        assert out["result"]["protocolVersion"] == PROTOCOL_VERSION
        assert out["result"]["capabilities"]["tools"] == {"listChanged": False}
        assert out["result"]["serverInfo"]["name"] == "brain4agent"

    def test_tools_listed(self, server: Server) -> None:
        out = server.handle(rpc(1, "tools/list"))
        names = {t["name"] for t in out["result"]["tools"]}
        assert names == {
            "b4a_remember",
            "b4a_supersede",
            "b4a_unsupersede",
            "b4a_recall",
            "b4a_ask",
            "b4a_session",
            "b4a_stats",
        }

    def test_every_tool_has_schema(self, server: Server) -> None:
        out = server.handle(rpc(1, "tools/list"))
        for tool in out["result"]["tools"]:
            assert tool["inputSchema"]["type"] == "object"
            assert tool["description"]

    def test_notification_gets_no_reply(self, server: Server) -> None:
        """A message without an id is a notification and must stay unanswered."""
        assert server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

    def test_ping(self, server: Server) -> None:
        assert server.handle(rpc(1, "ping"))["result"] == {}

    def test_unknown_method(self, server: Server) -> None:
        out = server.handle(rpc(1, "no/such/method"))
        assert out["error"]["code"] == -32601


class TestTools:
    def test_remember_returns_session(self, server: Server) -> None:
        out = call(server, "b4a_remember", {"content": "中文查询搜不到记忆"})
        assert "stored" in text_of(out) and "session" in text_of(out)
        assert out["result"]["isError"] is False

    def test_correct_memory_through_mcp(self, server: Server) -> None:
        old_reply = call(
            server,
            "b4a_remember",
            {
                "content": "AgentFS filesystem validation: 131 tests pass.",
                "session_id": "initial",
            },
        )
        new_reply = call(
            server,
            "b4a_remember",
            {
                "content": "All 134 SDK checks passed in WSL.",
                "session_id": "validated",
            },
        )
        old = json.loads(text_of(call(server, "b4a_session", {"session_id": "initial"})))[0]
        new = json.loads(text_of(call(server, "b4a_session", {"session_id": "validated"})))[0]
        assert old["id"] in text_of(old_reply)
        assert new["id"] in text_of(new_reply)

        args = {"old_id": old["id"], "new_id": new["id"]}
        for _ in range(2):  # A retried tool call is harmless.
            reply = call(server, "b4a_supersede", args)
            assert reply["result"]["isError"] is False
            assert json.loads(text_of(reply)) == args

        result = json.loads(text_of(call(server, "b4a_recall", {"query": "filesystem"})))
        assert [e["session_id"] for e in result["evidence"]] == ["validated"]
        assert result["evidence"][0]["memory_id"] == new["id"]
        history = json.loads(text_of(call(server, "b4a_session", {"session_id": "initial"})))
        assert history[0]["content"] == old["content"]
        assert history[0]["superseded_by"] == new["id"]

        from brain4agent import MemoryStore

        with MemoryStore(server.store.path) as reopened:
            assert reopened.memory(old["id"]).superseded_by == new["id"]
            assert reopened.search("filesystem").best().session_id == "validated"

    @pytest.mark.parametrize(
        "args",
        [
            {},
            {"old_id": "", "new_id": "missing"},
            {"old_id": 3, "new_id": "missing"},
            {"old_id": "missing", "new_id": "also-missing"},
        ],
    )
    def test_invalid_supersession_is_tool_error(self, server: Server, args: dict) -> None:
        out = call(server, "b4a_supersede", args)
        assert out["result"]["isError"] is True
        assert len(server.store) == 0

    def test_supersession_rejects_self_and_cycles(self, server: Server) -> None:
        ids = [
            server.store.add(content) for content in ("initial tests", "new checks", "latest run")
        ]
        for old, new in [(ids[0], ids[1]), (ids[1], ids[2])]:
            assert (
                call(server, "b4a_supersede", {"old_id": old, "new_id": new})["result"]["isError"]
                is False
            )
        for old, new in [(ids[2], ids[2]), (ids[2], ids[0]), (ids[1], ids[0])]:
            out = call(server, "b4a_supersede", {"old_id": old, "new_id": new})
            assert out["result"]["isError"] is True
        assert server.store.memory(ids[0]).superseded_by == ids[1]
        assert server.store.memory(ids[1]).superseded_by == ids[2]
        assert server.store.memory(ids[2]).superseded_by is None
        assert server.store.search("initial").best().memory.id == ids[2]

    def test_remember_empty_content(self, server: Server) -> None:
        out = call(server, "b4a_remember", {"content": "   "})
        assert out["result"]["isError"] is True

    def test_remember_appends_to_session(self, server: Server) -> None:
        first = call(server, "b4a_remember", {"content": "第一轮"})
        sid = text_of(first).split()[-1]
        call(server, "b4a_remember", {"content": "第二轮", "session_id": sid})

        out = call(server, "b4a_session", {"session_id": sid})
        turns = json.loads(text_of(out))
        assert len(turns) == 2

    def test_remember_keeps_tags_when_distilling(
        self, server: Server, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`distil: true` must not drop the caller's tags.

        With no key configured -- the default install -- the distilling path
        degrades to storing the raw turn, and the tags used to disappear on the
        way through `store.remember`. An untagged memory is never excluded by a
        tag filter (`_visible`), so a write scoped to one project silently became
        visible in every scope.
        """
        monkeypatch.delenv("BRAIN4AGENT_LLM_KEY", raising=False)
        out = call(
            server,
            "b4a_remember",
            {"content": "主库是 PostgreSQL", "distil": True, "tags": ["scope:code"]},
        )
        assert out["result"]["isError"] is False, text_of(out)
        sid = text_of(out).split()[-1]
        tags = server.store.session(sid)[0].tags
        assert "scope:code" in tags
        assert "kind:raw" in tags
        assert any(t.startswith("date:") for t in tags)

        hit = call(server, "b4a_recall", {"query": "主库", "tags": ["scope:code"]})
        assert json.loads(text_of(hit))["found"] is True
        # A different scope must not see it. With tags dropped it was untagged,
        # and untagged memories match every filter.
        other = call(server, "b4a_recall", {"query": "主库", "tags": ["scope:ops"]})
        assert json.loads(text_of(other))["found"] is False

    def test_remember_adds_project_and_kind_tags(self, server: Server) -> None:
        """Where and what a memory is, written as tags so retrieval can filter (D-040)."""
        out = call(
            server,
            "b4a_remember",
            {"content": "主库迁移决策", "project": "brain4agent", "kind": "decision"},
        )
        sid = text_of(out).split()[-1]
        memory = server.store.session(sid)[0]
        assert "project:brain4agent" in memory.tags
        assert "kind:decision" in memory.tags
        assert memory.kind == "decision"

    def test_recall_returns_evidence(self, server: Server) -> None:
        call(server, "b4a_remember", {"content": "中文查询搜不到，根因在 keywords.py"})
        out = call(server, "b4a_recall", {"query": "中文查询为什么搜不到"})
        payload = json.loads(text_of(out))
        assert payload["found"] is True
        assert payload["evidence"]
        assert "keywords.py" in payload["evidence"][0]["text"]

    def test_recall_rows_carry_tags_and_time(self, server: Server) -> None:
        """A caller should see when and where a memory was written (D-040)."""
        call(
            server,
            "b4a_remember",
            {"content": "主库是 PostgreSQL", "project": "brain4agent"},
        )
        out = call(server, "b4a_recall", {"query": "主库"})
        row = json.loads(text_of(out))["evidence"][0]
        assert "project:brain4agent" in row["tags"]
        assert row["created_at"]
        assert row["kind"] == "raw"

    def test_recall_row_names_the_row_its_score_came_from(self, server: Server) -> None:
        """A redirected hit carries a score the returned row did not earn (D-045).

        Without ``score_source`` a row showing score 1.10 beside coverage 0.00 is
        unreadable: the caller has no way to tell that the number belongs to the
        memory that was replaced. The field is empty when nothing was redirected,
        so an ordinary hit does not carry a redundant pointer.
        """
        call(
            server,
            "b4a_remember",
            {
                "content": "kubernetes ingress kubernetes ingress controller config",
                "session_id": "old",
            },
        )
        call(
            server,
            "b4a_remember",
            {
                "content": "switched the deployment tool",
                "session_id": "new",
            },
        )
        old = json.loads(text_of(call(server, "b4a_session", {"session_id": "old"})))[0]["id"]
        new = json.loads(text_of(call(server, "b4a_session", {"session_id": "new"})))[0]["id"]
        call(server, "b4a_supersede", {"old_id": old, "new_id": new})
        row = json.loads(
            text_of(call(server, "b4a_recall", {"query": "kubernetes ingress controller"}))
        )["evidence"][0]
        assert row["memory_id"] == new
        assert row["score_source"] == old

    def test_recall_row_has_no_score_source_without_a_redirect(self, server: Server) -> None:
        call(server, "b4a_remember", {"content": "主库是 PostgreSQL"})
        row = json.loads(text_of(call(server, "b4a_recall", {"query": "主库"})))["evidence"][0]
        assert row["score_source"] == ""

    def test_recall_reports_missing_terms(self, server: Server) -> None:
        """The whole reason this server exists: say which word is absent."""
        call(server, "b4a_remember", {"content": "杭州测试机的地址是 203.0.113.42"})
        out = call(server, "b4a_recall", {"query": "杭州测试机上装的是什么数据库"})
        payload = json.loads(text_of(out))
        assert "数据库" in payload["corpus_missing"]

    def test_recall_miss(self, server: Server) -> None:
        call(server, "b4a_remember", {"content": "媒体投稿界面"})
        out = call(server, "b4a_recall", {"query": "完全无关的主题"})
        payload = json.loads(text_of(out))
        assert payload["found"] is False
        assert out["result"]["isError"] is False

    def test_recall_miss_reports_corpus_missing(self, server: Server) -> None:
        """found=false still carries the words nobody ever wrote down."""
        call(server, "b4a_remember", {"content": "杭州测试机的地址"})
        out = call(server, "b4a_recall", {"query": "zzzqqqxxx"})
        payload = json.loads(text_of(out))
        assert payload["found"] is False
        assert payload["corpus_missing"] == ["zzzqqqxxx"]
        assert "zzzqqqxxx" in payload["note"]

    def test_recall_empty_query(self, server: Server) -> None:
        out = call(server, "b4a_recall", {"query": ""})
        assert out["result"]["isError"] is True

    def test_recall_top_k_clamped(self, server: Server) -> None:
        for i in range(40):
            call(server, "b4a_remember", {"content": f"共同词汇 第{i}条"})
        out = call(server, "b4a_recall", {"query": "共同词汇", "top_k": 999})
        payload = json.loads(text_of(out))
        assert len(payload["evidence"]) <= 20

    def test_session_missing(self, server: Server) -> None:
        out = call(server, "b4a_session", {"session_id": "nope"})
        assert out["result"]["isError"] is True

    def test_stats(self, server: Server) -> None:
        call(server, "b4a_remember", {"content": "内容"})
        out = call(server, "b4a_stats", {})
        assert "turns 1" in text_of(out)

    def test_rejects_wrong_argument_types(self, server: Server) -> None:
        """A caller mistake is a tool error the model can read, not -32603."""
        cases = [
            ("b4a_recall", {"query": "测试", "top_k": "abc"}, "top_k"),
            ("b4a_recall", {"query": "测试", "top_k": 2.7}, "top_k"),
            ("b4a_remember", {"content": 42}, "content"),
            ("b4a_remember", {"content": "x", "session_id": 99}, "session_id"),
            ("b4a_remember", {"content": "x", "role": "hacker"}, "role"),
        ]
        for name, args, needle in cases:
            out = call(server, name, args)
            assert out["result"]["isError"], f"{name} {args} was accepted"
            assert needle in text_of(out), out
        assert len(server.store) == 0

    def test_rejects_non_object_arguments(self, server: Server) -> None:
        out = server.handle(rpc(2, "tools/call", {"name": "b4a_recall", "arguments": [1, 2]}))
        assert out["result"]["isError"]
        assert "must be an object" in text_of(out)

    def test_unknown_tool(self, server: Server) -> None:
        out = call(server, "no_such_tool", {})
        assert out["result"]["isError"] is True


class TestWire:
    @pytest.mark.parametrize("encoding", ["utf-8", "cp936", "ascii"])
    def test_stdio_works_under_locale(self, encoding: str, tmp_path: Path) -> None:
        """The server must work whatever the host streams default to.

        Three failures this covers:

        - ``cp936``: a Chinese Windows console. Before the fix the server read
          its UTF-8 input as GBK and died inside the read loop.
        - ``ascii``: a bare C locale, common in containers. Every non-ASCII byte
          raises unless the stream is pinned.
        - ``utf-8``: the case that always passed, kept so the others are
          comparable.

        The child is started *without* PYTHONIOENCODING in the default run; only
        PYTHONUTF8/PYTHONIOENCODING for the parameter under test is set.
        """
        db = tmp_path / f"{encoding.replace('-', '')}.db"
        env = {
            "BRAIN4AGENT_DB": str(db),
            "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
            "PYTHONIOENCODING": encoding,
            # Make sure UTF-8 mode does not mask the locale: the point is to
            # force the default streams to the given codec.
            "PYTHONUTF8": "0",
        }
        payload = json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "b4a_remember",
                    "arguments": {"content": "中文内容测试🐱"},
                },
            },
            ensure_ascii=False,
        )

        proc = subprocess.run(
            [sys.executable, "-m", "brain4agent.mcp_server"],
            input=(payload + "\n").encode("utf-8"),
            capture_output=True,
            env={**__import__("os").environ, **env},
            timeout=120,
        )

        stderr = proc.stderr.decode("utf-8", "replace")
        assert proc.returncode == 0, f"[{encoding}] {stderr}"
        assert proc.stdout, f"[{encoding}] no response"
        json.loads(proc.stdout.decode("utf-8"))

        from brain4agent import MemoryStore

        with MemoryStore(db) as store:
            contents = [t.content for turns in store._by_session.values() for t in turns]
        assert contents == ["中文内容测试🐱"], f"[{encoding}] stdout={proc.stdout!r}"

    def test_stdio_roundtrip(self, tmp_path: Path) -> None:
        """The real process, the real stream -- stdout must be JSON only."""
        db = tmp_path / "wire.db"
        # No PYTHONIOENCODING on purpose: the server must pin its own streams.
        # Setting it here is what let a cp936-only failure reach a release.
        env = {
            "BRAIN4AGENT_DB": str(db),
            "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
        }
        messages = [
            rpc(1, "initialize"),
            rpc(2, "tools/list"),
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            rpc(3, "tools/call", {"name": "b4a_remember", "arguments": {"content": "中文测试"}}),
            rpc(4, "tools/call", {"name": "b4a_recall", "arguments": {"query": "中文测试"}}),
        ]
        stdin = "\n".join(json.dumps(m) for m in messages) + "\n"

        proc = subprocess.run(
            [sys.executable, "-m", "brain4agent.mcp_server"],
            input=stdin,
            capture_output=True,
            text=True,
            encoding="utf-8",
            env={**__import__("os").environ, **env},
            timeout=120,
        )

        assert proc.returncode == 0, proc.stderr
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        # Four replies: the notification produces none.
        assert len(lines) == 4, proc.stdout

        for line in lines:
            parsed = json.loads(line)  # every stdout line must parse
            assert parsed["jsonrpc"] == "2.0"

        assert json.loads(lines[0])["result"]["serverInfo"]["name"] == "brain4agent"
        assert "中文测试" in lines[3]
