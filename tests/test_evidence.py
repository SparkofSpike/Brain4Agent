"""Tests for the evidence layer.

The point of this module is that it computes no verdict. What is tested is that
the checks it does report are correct and explainable -- a caller that trusts
``missing_terms`` must not be told a term is missing when it is present, or
present when the whole corpus lacks it.

These tests exercise the shipping implementation. Until D-035 they imported
``bench.zh.evidence``, a second copy that no benchmark script called.
"""

from __future__ import annotations

from pathlib import Path

from brain4agent import MemoryStore
from brain4agent import evidence as evidence_module
from brain4agent.evidence import Evidence, SearchResult, describe, question_terms


def _seeded(tmp_path: Path) -> MemoryStore:
    store = MemoryStore(tmp_path / "e.db")
    store.add("杭州那台测试机的地址是 203.0.113.42，部署目录 /opt/demo-app", session_id="s1")
    store.add("媒体投稿界面增加了定时投放功能", session_id="s2")
    store.add("E 盘清理释放了 110.06GB", session_id="s3")
    return store


class TestQuestionTerms:
    def test_drops_interrogatives(self) -> None:
        assert "什么" not in question_terms("杭州测试机上装的是什么数据库？")

    def test_drops_filler(self) -> None:
        assert question_terms("的了是在") == []

    def test_keeps_specific_nouns(self) -> None:
        joined = "".join(question_terms("杭州测试机上装的是什么数据库？"))
        assert "数据库" in joined or "数据" in joined

    def test_question_terms_never_contain_a_line_separator(self) -> None:
        """No term may hold a line separator (D-072).

        The dated read decides ``corpus_missing`` with `t not in "\n".join(...)`.
        A term containing the separator would match the join no matter what the
        sessions hold, and the word would be reported as present forever -- the
        false-negative mirror of the 27 false abstentions D-018 exists to prevent.
        Both tokenisers split on every separator, so this cannot happen today;
        the test fails the day a phrase-aware tokeniser starts returning one.
        """
        separators = [
            "\n",
            "\r",
            "\t",
            "\x0b",
            "\x0c",
            "\x1c",
            "\x1d",
            "\x1e",
            "\x85",
            "\u2028",
            "\u2029",
        ]
        queries = [
            "媒体投稿界面的部署目录在哪",
            "what is the deploy dir\nand the port",
            "alpha\nbeta\tgamma  delta",
            "a\u2028b\u2029c",
            "数据库\n",
            "中文\n混合english mix",
            "IP 192.0.2.1\n掩码 255.255.255.0",
            "version 1.2.3\r\nbuild 4567",
        ]
        for query in queries:
            for term in question_terms(query):
                for sep in separators:
                    assert sep not in term, (query, term, repr(sep))

    def test_longest_first(self) -> None:
        terms = question_terms("媒体投稿界面的定时投放")
        if len(terms) > 1:
            assert len(terms[0]) >= len(terms[-1])


class TestSearch:
    def test_returns_matching_session(self, tmp_path: Path) -> None:
        with _seeded(tmp_path) as store:
            r = store.search("杭州测试机的地址", top_k=3)
            assert not r.empty
            assert r.evidence[0].session_id == "s1"

    def test_reports_missing_terms_for_unanswerable_question(self, tmp_path: Path) -> None:
        """The signal a caller needs: what the question asks for that is absent."""
        with _seeded(tmp_path) as store:
            r = store.search("杭州测试机上装的是什么数据库？", top_k=1)
            assert not r.empty
            missing = " ".join(r.evidence[0].missing_terms)
            assert "数据库" in missing or "数据" in missing

    def test_no_missing_terms_for_answerable_question(self, tmp_path: Path) -> None:
        with _seeded(tmp_path) as store:
            r = store.search("杭州测试机的地址", top_k=1)
            assert not r.empty
            # "地址" is present in s1, so it must not be reported missing.
            assert "地址" not in r.evidence[0].missing_terms

    def test_coverage_is_bounded(self, tmp_path: Path) -> None:
        with _seeded(tmp_path) as store:
            for e in store.search("杭州测试机的地址", top_k=3).evidence:
                assert 0.0 <= e.coverage <= 1.0

    def test_term_frequencies_count_sessions(self, tmp_path: Path) -> None:
        """An agent needs to know when its query words are everywhere (D-039)."""
        with _seeded(tmp_path) as store:
            store.add("媒体平台凭据误报", session_id="s4")
            r = store.search("媒体 投稿", top_k=5)
            assert r.term_frequencies.get("媒体") == 2
            assert r.term_frequencies.get("投稿") == 1

    def test_term_frequencies_report_absent_terms(self, tmp_path: Path) -> None:
        with _seeded(tmp_path) as store:
            r = store.search("zzzqqq", top_k=1)
            assert r.term_frequencies == {"zzzqqq": 0}

    def test_related_terms_offer_words_the_query_lacks(self, tmp_path: Path) -> None:
        """The corpus suggests the third word a two-word query needs (D-040)."""
        with _seeded(tmp_path) as store:
            r = store.search("媒体 投稿", top_k=2)
            assert r.related_terms
            assert "媒体" not in r.related_terms
            assert "投稿" not in r.related_terms

    def test_empty_corpus_query_returns_no_evidence(self, tmp_path: Path) -> None:
        with _seeded(tmp_path) as store:
            r = store.search("zzzz", top_k=3)
            assert r.empty
            assert r.sessions_searched == 3
            assert "zzzz" in r.corpus_missing

    def test_top_k_respected(self, tmp_path: Path) -> None:
        with _seeded(tmp_path) as store:
            r = store.search("测试机 地址 媒体投稿 清理", top_k=2)
            assert len(r.evidence) <= 2

    def test_sessions_not_turns(self, tmp_path: Path) -> None:
        """An answer spread over a session must be visible to the caller."""
        with MemoryStore(tmp_path / "t.db") as store:
            sid = store.new_session()
            store.add("杭州测试机", session_id=sid)
            store.add("上面装的是 PostgreSQL", session_id=sid)
            r = store.search("杭州测试机上装的是什么数据库", top_k=1)
            assert not r.empty
            missing = " ".join(r.evidence[0].missing_terms)
            # The answer word appears in turn 2 of the same session, so the term
            # must not be reported missing just because turn 1 lacks it.
            assert "postgresql" not in missing.lower()

    def test_evidence_is_ranked_by_score(self, tmp_path: Path) -> None:
        with _seeded(tmp_path) as store:
            scores = [e.score for e in store.search("媒体投稿 定时投放", top_k=3).evidence]
            assert scores == sorted(scores, reverse=True)

    def test_corpus_missing_is_not_session_missing(self, tmp_path: Path) -> None:
        """D-018: absent from one session says nothing about the corpus.

        The assertion is substring-based because tokenisation depends on whether
        jieba is installed: with it the missing term is 数据库, without it the
        bigram path reports 数据 and 据库 separately. Both are the same signal.
        """
        with _seeded(tmp_path) as store:
            r = store.search("媒体投稿界面的部署目录 数据库", top_k=3)
            missing = " ".join(r.corpus_missing)
            assert "数据" in missing
            assert "部署" not in r.corpus_missing
            by_session = {e.session_id: e.missing_terms for e in r.evidence}
            assert "部署" in by_session["s2"]
            assert "媒体" in by_session["s1"]


class TestCorpusSummary:
    def test_undated_read_derives_corpus_answers_from_frequencies(self, tmp_path: Path) -> None:
        """``corpus_missing`` and ``corpus_terms`` are the frequencies read back (D-072).

        On an undated read both are functions of ``term_frequencies``: a term is
        corpus-missing exactly when its count is zero, and the corpus holds the
        terms counted above zero. Drift between the two would mean a caller is
        told a word is absent while it is ranked, or the reverse.
        """
        with _seeded(tmp_path) as store:
            r = store.search("媒体投稿界面的部署目录 zzzqqq", top_k=3)
            assert r.term_frequencies
            assert set(r.corpus_missing) == {t for t, f in r.term_frequencies.items() if not f}
            assert r.corpus_terms == sum(1 for f in r.term_frequencies.values() if f)

    def test_dated_read_keeps_the_two_meanings_apart(self, tmp_path: Path) -> None:
        """Frequency and coverage stay inside the era; missing stays about the store."""
        with MemoryStore(tmp_path / "e.db") as store:
            store.add("媒体投稿界面增加了定时投放功能", session_id="s1", valid_from="2026-01-01")
            store.add("磁盘告警日志写入 /var/log/demo", session_id="s2", valid_from="2026-09-01")
            r = store.search("媒体 磁盘 zzzqqq", top_k=5, as_of="2026-03-01")
            assert r.term_frequencies.get("媒体") == 1
            assert r.term_frequencies.get("磁盘") == 0
            assert r.corpus_terms == sum(1 for f in r.term_frequencies.values() if f)
            # 磁盘 exists in the store, only later than the era: not missing.
            assert "磁盘" not in r.corpus_missing
            assert "zzzqqq" in r.corpus_missing


class TestTermFrequencyMemo:
    """The per-store term -> session-count memo and its invalidation (D-075)."""

    def test_counts_are_reused_and_a_local_add_drops_them(self, tmp_path: Path) -> None:
        with MemoryStore(tmp_path / "e.db") as store:
            store.add("alpha beta gamma", session_id="s1")
            first = store.search("alpha beta zzzqqq", top_k=3)
            assert first.term_frequencies == {"zzzqqq": 0, "alpha": 1, "beta": 1}
            assert store._term_df == {"zzzqqq": 0, "alpha": 1, "beta": 1}  # noqa: SLF001
            second = store.search("alpha beta zzzqqq", top_k=3)
            assert second.term_frequencies == first.term_frequencies
            # A new session holding alpha moves the count. A memo that survived the
            # append would still answer 1 here.
            store.add("alpha delta", session_id="s2")
            assert store._term_df == {}  # noqa: SLF001
            third = store.search("alpha beta zzzqqq", top_k=3)
            assert third.term_frequencies == {"zzzqqq": 0, "alpha": 2, "beta": 1}

    def test_forget_and_a_sibling_write_drop_the_memo(self, tmp_path: Path) -> None:
        db = tmp_path / "e.db"
        with MemoryStore(db) as store:
            store.add("alpha beta", session_id="s1")
            store.add("alpha gamma", session_id="s2")
            first = store.search("alpha beta", top_k=3)
            assert first.term_frequencies == {"alpha": 2, "beta": 1}
            store.forget_session("s1")
            assert store._term_df == {}  # noqa: SLF001
            after_forget = store.search("alpha beta", top_k=3)
            assert after_forget.term_frequencies == {"alpha": 1, "beta": 0}
            # A write from another connection is picked up by _ensure_fresh: the
            # reload must clear the memo together with the snapshot it describes.
            with MemoryStore(db) as sibling:
                sibling.add("beta delta", session_id="s3")
            after_sibling = store.search("alpha beta", top_k=3)
            assert after_sibling.term_frequencies == {"alpha": 1, "beta": 1}

    def test_dated_read_does_not_take_or_touch_the_undated_memo(self, tmp_path: Path) -> None:
        with MemoryStore(tmp_path / "e.db") as store:
            store.add("媒体投稿界面", session_id="s1", valid_from="2026-01-01")
            store.add("媒体磁盘告警", session_id="s2", valid_from="2026-09-01")
            undated = store.search("媒体 磁盘", top_k=5)
            assert undated.term_frequencies == {"媒体": 2, "磁盘": 1}
            memo = dict(store._term_df)  # noqa: SLF001
            assert memo["媒体"] == 2
            dated = store.search("媒体 磁盘", top_k=5, as_of="2026-03-01")
            # The era holds one 媒体 and no 磁盘, although the store-wide memo says 2/1.
            assert dated.term_frequencies == {"媒体": 1, "磁盘": 0}
            assert store._term_df == memo  # noqa: SLF001

    def test_the_memo_empties_at_its_cap(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.setattr(evidence_module, "TERM_DF_CACHE_MAX", 2)
        with MemoryStore(tmp_path / "e.db") as store:
            store.add("alpha beta gamma delta", session_id="s1")
            r = store.search("alpha beta gamma delta", top_k=2)
            assert r.term_frequencies == {"alpha": 1, "gamma": 1, "delta": 1, "beta": 1}
            assert len(store._term_df) <= 2  # noqa: SLF001


class TestDescribe:
    def test_empty(self, tmp_path: Path) -> None:
        with _seeded(tmp_path) as store:
            assert "no evidence" in describe(store.search("zzzz", top_k=3))

    def test_mentions_missing(self, tmp_path: Path) -> None:
        with _seeded(tmp_path) as store:
            text = describe(store.search("杭州测试机上装的是什么数据库？", top_k=1))
            # 数据 is the substring both tokenisers produce: 数据库 with jieba,
            # 数据 + 据库 without it.
            assert "数据" in text


class TestAccessFallback:
    def test_annotate_credits_memory_id_when_no_match_id(self, tmp_path: Path) -> None:
        """A hand-built Evidence has no matched id; the counter falls back."""
        with _seeded(tmp_path) as store:
            mid = store.add("单独的一条记忆", session_id="s9")
            mem = store.memory(mid)
            assert mem is not None
            store._annotate(
                SearchResult(
                    query="q",
                    evidence=[Evidence(mem, 1.0, 1.0)],
                    corpus_terms=1,
                    sessions_searched=1,
                )
            )
            assert store.memory(mid).accesses == 1  # type: ignore[union-attr]

    def test_positional_arguments_keep_their_meaning(self) -> None:
        """`possible_duplicates` stays the fifth positional field."""

        class _Mem:
            id = "m1"
            session_id = "s1"
            content = "x"

        e = Evidence(_Mem(), 1.0, 1.0, [], ["dup-of-x"])
        assert e.possible_duplicates == ["dup-of-x"]
        assert e.matched_memory_id == ""
