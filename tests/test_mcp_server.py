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
            "b4a_reinforce",
            "b4a_forget_decayed",
            "b4a_duplicates",
            "b4a_grave",
            "b4a_restore",
            "b4a_compact",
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


class TestForgettingThroughTools:
    """The forgetting surface, which used to exist only as library methods.

    The failure mode it has to rule out is the one measured on the real store:
    decay every row uniformly, then prune at the default floor, and 45 passes
    delete everything while 44 delete nothing. Every test here is about the
    delete step refusing to be that.
    """

    @staticmethod
    def _stored_id(reply: dict) -> str:
        # "stored 1 memories (<id>) in session <sid>"; with several ids the
        # paren group is comma-separated, so cut at ")" before splitting.
        inner = text_of(reply).split("(", 1)[1].split(")", 1)[0]
        return inner.split(",", 1)[0].strip()

    def test_reinforce(self, server: Server) -> None:
        mid = self._stored_id(call(server, "b4a_remember", {"content": "主库是 MySQL"}))
        out = call(server, "b4a_reinforce", {"memory_id": mid})
        assert json.loads(text_of(out))["weight"] == 0.53

    def test_reinforce_unknown_id(self, server: Server) -> None:
        out = call(server, "b4a_reinforce", {"memory_id": "nope"})
        assert out["result"]["isError"] is True
        assert "no such memory" in text_of(out)

    def test_reinforce_rejects_empty_id(self, server: Server) -> None:
        out = call(server, "b4a_reinforce", {"memory_id": ""})
        assert out["result"]["isError"] is True

    def test_forget_decayed_defaults_to_a_dry_run(self, server: Server) -> None:
        """No ``apply`` means nothing is deleted, and the reply says so."""
        call(server, "b4a_remember", {"content": "一条会被衰减的记忆"})
        out = call(server, "b4a_forget_decayed", {"floor": 0.9, "decay": False})
        payload = json.loads(text_of(out))
        assert payload["would_delete"] == 1
        assert "deleted" not in payload
        assert len(server.store) == 1

    def test_forget_decayed_applies(self, server: Server) -> None:
        call(server, "b4a_remember", {"content": "一条会被衰减的记忆"})
        out = call(server, "b4a_forget_decayed", {"floor": 0.9, "decay": False, "apply": True})
        payload = json.loads(text_of(out))
        assert payload["deleted"] == 1
        assert len(server.store) == 0

    def test_forget_decayed_refuses_to_empty_the_store(self, server: Server) -> None:
        """Decay keeps used memories, so a uniform wipe is evidence of a bad floor.

        The guard only stands up at MIN_ROWS_FOR_GUARD rows, so this has to build
        a store at least that big -- a three-row fixture would test the exemption
        instead of the guard.
        """
        for i in range(12):
            call(server, "b4a_remember", {"content": f"第 {i} 条普通记忆"})
        out = call(
            server,
            "b4a_forget_decayed",
            {"floor": 0.9, "decay": False, "apply": True},
        )
        assert out["result"]["isError"] is True
        assert "refusing to delete" in text_of(out)
        assert len(server.store) == 12

    def test_forget_decayed_skips_what_search_used(self, server: Server) -> None:
        """45 passes with ``apply`` is the real path, not a dry run.

        The store is one row, so the bulk guard's small-sample exemption is what
        lets the delete run at all -- which is the point: if ``protect_accessed``
        were off, this row falls below 0.05 at pass 45 and gets deleted, exactly
        the wipe the guard exists to prevent.
        """
        call(server, "b4a_remember", {"content": "主库是 MySQL"})
        call(server, "b4a_recall", {"query": "MySQL"})
        # 45 passes is the number that wiped the real store; here it must not.
        for _ in range(45):
            call(server, "b4a_forget_decayed", {"decay": True, "floor": 0.05, "apply": True})
        assert len(server.store) == 1


class TestBitemporalThroughTools:
    """The window must be reachable through the tool surface, not only the library.

    A parameter that ``MemoryStore.add`` accepts but ``b4a_remember`` never
    forwards is a feature no MCP client has, and the library tests would still be
    green. Each case here drives the argument through ``handle`` exactly as a
    caller would.
    """

    def test_remember_accepts_a_backdated_valid_from(self, server: Server) -> None:
        out = call(server, "b4a_remember", {"content": "主库是 MySQL", "valid_from": "2026-01-15"})
        assert out["result"]["isError"] is False, text_of(out)
        sid = text_of(out).split()[-1]
        mem = server.store.session(sid)[0]
        assert mem.valid_from == "2026-01-15T00:00:00+00:00"
        # Backdated on purpose: the fact became true before anyone wrote it down,
        # and collapsing the two would make the window meaningless.
        assert mem.created_at != mem.valid_from

    def test_remember_rejects_a_non_instant(self, server: Server) -> None:
        out = call(
            server, "b4a_remember", {"content": "主库是 MySQL", "valid_from": "last tuesday"}
        )
        assert out["result"]["isError"] is True
        assert "ISO" in text_of(out)
        assert len(server.store) == 0

    def test_supersede_takes_an_explicit_valid_to(self, server: Server) -> None:
        call(
            server,
            "b4a_remember",
            {"content": "主库是 MySQL", "session_id": "before", "valid_from": "2026-01-15"},
        )
        call(
            server,
            "b4a_remember",
            {"content": "主库已迁移 PostgreSQL", "session_id": "after", "valid_from": "2026-05-01"},
        )
        old = json.loads(text_of(call(server, "b4a_session", {"session_id": "before"})))[0]["id"]
        new = json.loads(text_of(call(server, "b4a_session", {"session_id": "after"})))[0]["id"]
        out = call(
            server,
            "b4a_supersede",
            {"old_id": old, "new_id": new, "valid_to": "2026-04-01"},
        )
        assert out["result"]["isError"] is False, text_of(out)
        turns = json.loads(text_of(call(server, "b4a_session", {"session_id": "before"})))
        # The closing instant is only observable here: b4a_supersede answers with
        # the ids it was handed and says nothing about when the window closed.
        assert turns[0]["valid_to"] == "2026-04-01T00:00:00+00:00"

    def test_as_of_answers_the_era_it_names(self, server: Server) -> None:
        call(
            server,
            "b4a_remember",
            {"content": "主库是 MySQL", "session_id": "planned", "valid_from": "2026-02-01"},
        )
        call(
            server,
            "b4a_remember",
            {"content": "主库是 PostgreSQL", "session_id": "live", "valid_from": "2026-05-01"},
        )
        planned = json.loads(text_of(call(server, "b4a_session", {"session_id": "planned"})))[0]
        live = json.loads(text_of(call(server, "b4a_session", {"session_id": "live"})))[0]
        call(server, "b4a_supersede", {"old_id": planned["id"], "new_id": live["id"]})

        early = json.loads(
            text_of(call(server, "b4a_recall", {"query": "主库", "as_of": "2026-03-01"}))
        )
        assert [e["session_id"] for e in early["evidence"]] == ["planned"]
        late = json.loads(
            text_of(call(server, "b4a_recall", {"query": "主库", "as_of": "2026-06-01"}))
        )
        assert [e["session_id"] for e in late["evidence"]] == ["live"]

    def test_as_of_does_not_see_a_fact_that_has_not_started(self, server: Server) -> None:
        """A future-dated memory is invisible, which is what lets a caller enter
        a fact under its real date instead of today's."""
        call(
            server,
            "b4a_remember",
            {"content": "主库是 PostgreSQL", "valid_from": "2026-09-01"},
        )
        payload = json.loads(
            text_of(call(server, "b4a_recall", {"query": "主库", "as_of": "2026-06-01"}))
        )
        assert payload["found"] is False
        # The whole corpus does hold 主库 -- only not yet at that instant. Both
        # halves matter: the empty result is the window working, and the empty
        # corpus_missing is the window not lying about why.
        assert payload["corpus_missing"] == []
        assert payload["sessions_searched"] >= 1
        # Neither the "never contained" note nor the whole-corpus "no session
        # shares any term" note is right here: both read as statements about
        # the store as a whole, and this is a statement about one instant.
        assert "as of" in payload["note"], payload["note"]
        assert "never" not in payload["note"], payload["note"]

    def test_a_missing_word_is_still_called_missing_under_a_window(self, server: Server) -> None:
        """A dated read must not lose the one signal that explains a refusal.

        Tying corpus_missing to the era fixed the false "never contained" and
        could easily have overcorrected into "nothing is ever missing", which
        would drop the strongest abstention signal D-008/D-012 found.
        """
        call(server, "b4a_remember", {"content": "主库是 PostgreSQL", "valid_from": "2026-01-15"})
        payload = json.loads(
            text_of(call(server, "b4a_recall", {"query": "主库 RocketMQ", "as_of": "2030-03-01"}))
        )
        assert payload["found"] is True, payload
        # A non-empty result under a window must still name the word no era holds:
        # it is the one signal that explains why the coverage of this row is not 1.
        assert payload["corpus_missing"] == ["rocketmq"], payload["corpus_missing"]

    def test_an_empty_dated_result_still_names_the_word_no_era_holds(self, server: Server) -> None:
        """The two empty results are not the same empty result.

        The row exists but has not started, so the era is empty -- *and* the
        query asked for a word the whole corpus never held. corpus_missing is a
        fact about the corpus, so nothing about the window can suppress it.

        This is the one path where three conditions meet: found false, a non-empty
        corpus_missing, and a date. Without it, code that answers "never" with
        "did not contain as of X" still passes every other test here, because
        every other test either finds something or is undated.
        """
        call(server, "b4a_remember", {"content": "主库是 PostgreSQL", "valid_from": "2026-01-15"})
        payload = json.loads(
            text_of(call(server, "b4a_recall", {"query": "主库 RocketMQ", "as_of": "2025-06-01"}))
        )
        assert payload["found"] is False, payload
        assert payload["corpus_missing"] == ["rocketmq"], payload["corpus_missing"]
        # "never" is the true statement: no era holds this word, including the
        # ones after the date asked about, so a caller must not wait for one.
        assert "never contained" in payload["note"], payload["note"]
        assert "as of" not in payload["note"], payload["note"]

    def test_recall_rejects_a_non_instant_as_of(self, server: Server) -> None:
        """A bad date is a caller mistake, so it must read as a tool error.

        Left uncaught it reached the dispatcher's catch-all and came back as
        ``-32603 internal error``, which reads like the server is broken rather
        than like the argument is wrong -- the model has no reason to retry.
        """
        call(server, "b4a_remember", {"content": "主库是 PostgreSQL"})
        out = call(server, "b4a_recall", {"query": "主库", "as_of": "last tuesday"})
        assert out["result"]["isError"] is True, out
        assert "as_of" in text_of(out)

    def test_recall_rows_carry_the_window(self, server: Server) -> None:
        """A row judged by a window must show the window it was judged by."""
        call(server, "b4a_remember", {"content": "主库是 PostgreSQL", "valid_from": "2026-01-15"})
        row = json.loads(text_of(call(server, "b4a_recall", {"query": "主库"})))["evidence"][0]
        assert row["valid_from"] == "2026-01-15T00:00:00+00:00"
        assert row["valid_to"] is None

    def test_recall_rows_carry_the_transaction_window(self, server: Server) -> None:
        """A backdated fact must not look like it had always been known."""
        call(
            server,
            "b4a_remember",
            {"content": "主库是 MySQL", "valid_from": "2026-01-15", "known_from": "2026-08-10"},
        )
        row = json.loads(text_of(call(server, "b4a_recall", {"query": "主库"})))["evidence"][0]
        assert row["valid_from"] == "2026-01-15T00:00:00+00:00"
        assert row["known_from"] == "2026-08-10T00:00:00+00:00"
        assert row["known_to"] is None
        # Two axes, two instants -- the pair is not decoration, it is the fact
        # that the era and this store's belief are different things.
        assert row["valid_from"] != row["known_from"]

    def test_remember_rejects_a_non_instant_known_from(self, server: Server) -> None:
        """Same courtesy as ``valid_from``: a mistyped date names the parameter."""
        out = call(server, "b4a_remember", {"content": "主库是 MySQL", "known_from": "yesterday"})
        assert out["result"]["isError"] is True
        assert "ISO" in text_of(out)
        assert len(server.store) == 0

    def test_supersede_takes_an_known_to(self, server: Server) -> None:
        """The belief may outlive the era: the store can learn late.

        The point is a belief that hardens *after* the fact itself changed --
        true until 2026-06-01, believed until 2026-09-01. Both `known_from`
        values have to be stated, or they default to `now()` and the explicit
        `known_to` lands before them, which is an inverted belief window and is
        refused (D-054).
        """
        call(
            server,
            "b4a_remember",
            {
                "content": "主库是 MySQL",
                "session_id": "before",
                "valid_from": "2026-01-15",
                "known_from": "2026-01-15",
            },
        )
        call(
            server,
            "b4a_remember",
            {
                "content": "主库已迁移 PostgreSQL",
                "session_id": "after",
                "valid_from": "2026-06-01",
                "known_from": "2026-01-15",
            },
        )
        old = json.loads(text_of(call(server, "b4a_session", {"session_id": "before"})))[0]["id"]
        new = json.loads(text_of(call(server, "b4a_session", {"session_id": "after"})))[0]["id"]
        out = call(
            server,
            "b4a_supersede",
            {"old_id": old, "new_id": new, "known_to": "2026-09-01"},
        )
        assert out["result"]["isError"] is False, text_of(out)
        turns = json.loads(text_of(call(server, "b4a_session", {"session_id": "before"})))
        assert turns[0]["known_to"] == "2026-09-01T00:00:00+00:00"

    def test_known_as_of_answers_what_was_believed(self, server: Server) -> None:
        """July: the fact was already false, but nobody had told the store.

        The same timeline the CLI and library tests use: true from January,
        changed in June, learned in August.
        """
        call(
            server,
            "b4a_remember",
            {
                "content": "deploy is 192.0.2.10",
                "session_id": "old",
                "valid_from": "2026-01-15",
                "known_from": "2026-01-15",
            },
        )
        call(
            server,
            "b4a_remember",
            {
                "content": "deploy is 198.51.100.7",
                "session_id": "new",
                "valid_from": "2026-06-01",
                "known_from": "2026-08-10",
            },
        )
        old = json.loads(text_of(call(server, "b4a_session", {"session_id": "old"})))[0]["id"]
        new = json.loads(text_of(call(server, "b4a_session", {"session_id": "new"})))[0]["id"]
        call(server, "b4a_supersede", {"old_id": old, "new_id": new})

        believed = json.loads(
            text_of(call(server, "b4a_recall", {"query": "deploy", "known_as_of": "2026-07-01"}))
        )
        assert [e["session_id"] for e in believed["evidence"]] == ["old"]
        corrected = json.loads(
            text_of(call(server, "b4a_recall", {"query": "deploy", "known_as_of": "2026-09-01"}))
        )
        assert [e["session_id"] for e in corrected["evidence"]] == ["new"]

    def test_the_two_axes_disagree_on_the_same_date(self, server: Server) -> None:
        """One date, two questions, two answers -- the reason there are two."""
        call(
            server,
            "b4a_remember",
            {
                "content": "deploy is 192.0.2.10",
                "session_id": "old",
                "valid_from": "2026-01-15",
                "known_from": "2026-01-15",
            },
        )
        call(
            server,
            "b4a_remember",
            {
                "content": "deploy is 198.51.100.7",
                "session_id": "new",
                "valid_from": "2026-06-01",
                "known_from": "2026-08-10",
            },
        )
        old = json.loads(text_of(call(server, "b4a_session", {"session_id": "old"})))[0]["id"]
        new = json.loads(text_of(call(server, "b4a_session", {"session_id": "new"})))[0]["id"]
        call(server, "b4a_supersede", {"old_id": old, "new_id": new})

        believed = json.loads(
            text_of(call(server, "b4a_recall", {"query": "deploy", "known_as_of": "2026-07-01"}))
        )
        happened = json.loads(
            text_of(call(server, "b4a_recall", {"query": "deploy", "as_of": "2026-07-01"}))
        )
        assert [e["session_id"] for e in believed["evidence"]] == ["old"]
        assert [e["session_id"] for e in happened["evidence"]] == ["new"]

    def test_both_axes_at_once_must_both_agree(self, server: Server) -> None:
        """Believed then and true then is not the same as either axis alone."""
        call(
            server,
            "b4a_remember",
            {
                "content": "deploy is 192.0.2.10",
                "session_id": "old",
                "valid_from": "2026-01-15",
                "known_from": "2026-01-15",
            },
        )
        call(
            server,
            "b4a_remember",
            {
                "content": "deploy is 198.51.100.7",
                "session_id": "new",
                "valid_from": "2026-06-01",
                "known_from": "2026-08-10",
            },
        )
        old = json.loads(text_of(call(server, "b4a_session", {"session_id": "old"})))[0]["id"]
        new = json.loads(text_of(call(server, "b4a_session", {"session_id": "new"})))[0]["id"]
        call(server, "b4a_supersede", {"old_id": old, "new_id": new})

        # True in March and believed in July: the old fact answers both.
        both = json.loads(
            text_of(
                call(
                    server,
                    "b4a_recall",
                    {"query": "deploy", "as_of": "2026-03-01", "known_as_of": "2026-07-01"},
                )
            )
        )
        assert [e["session_id"] for e in both["evidence"]] == ["old"]
        # True in March but believed only from September: nothing satisfies both.
        neither = json.loads(
            text_of(
                call(
                    server,
                    "b4a_recall",
                    {"query": "deploy", "as_of": "2026-03-01", "known_as_of": "2026-09-01"},
                )
            )
        )
        assert neither["found"] is False
        assert neither["corpus_missing"] == []

    def test_an_empty_known_as_of_result_names_the_right_cause(self, server: Server) -> None:
        """The words are in the corpus; the instant is what refused them.

        An empty result has three causes and they are not interchangeable. When
        only the transaction axis is given, "no session shares any term with the
        query" reads as a statement about the whole corpus and sends the caller
        hunting for a spelling mistake that does not exist -- the same false
        attribution D-018 fixed for ``as_of``.
        """
        call(
            server,
            "b4a_remember",
            {"content": "主库是 PostgreSQL", "known_from": "2026-08-10"},
        )
        payload = json.loads(
            text_of(call(server, "b4a_recall", {"query": "主库", "known_as_of": "2026-07-01"}))
        )
        assert payload["found"] is False, payload
        assert payload["corpus_missing"] == []
        assert "shares any term" not in payload["note"], payload["note"]
        assert "2026-07-01" in payload["note"], payload["note"]

    def test_recall_rejects_a_non_instant_known_as_of(self, server: Server) -> None:
        """--known-as-of is a date like --as-of, and fails the same way."""
        call(server, "b4a_remember", {"content": "主库是 PostgreSQL"})
        out = call(server, "b4a_recall", {"query": "主库", "known_as_of": "last tuesday"})
        assert out["result"]["isError"] is True, out
        assert "known_as_of" in text_of(out)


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
