"""The proximity re-rank: where a query's words sit, not just whether they appear.

Five properties, each of which would be a silent behavioural bug if it broke:

- concentrated beats scattered, and that is the only thing the signal measures
- a document too short to have a passage is left alone
- a keyword query is left alone -- two words are not enough for the signal to be
  anything but noise (measured on the real store, D-042)
- an equal boosted score is resolved by insertion order, not by document order
- `top_k` truncates the ranking instead of reordering it

Every fixture here clears the three-window length floor and the five-term query
floor unless the test is *about* one of those guards. That rule is not tidiness:
an earlier version of this file asserted properties over 35-69 token documents,
where proximity never ran, so deleting the guard it named left the test green
(D-042). Each guard test below is arranged so that removing its guard flips the
result -- the ordering with and without the bonus is deliberately inverted.
"""

from __future__ import annotations

import importlib
import random
from pathlib import Path

from brain4agent import MemoryStore
from brain4agent.tokenize import BM25, _window_proximity_from_positions, window_proximity


def _doc(word: str, n: int = 30) -> str:
    return " ".join([word] * n)


def test_proximity_prefers_a_concentrated_passage() -> None:
    # Same words, same count, different layout: `near` keeps them together.
    near = "alpha beta gamma delta " + _doc("filler")
    far = "alpha " + _doc("filler", 15) + " beta " + _doc("filler", 15) + " gamma delta"
    tokens_near = near.split()
    tokens_far = far.split()
    terms = ["alpha", "beta", "gamma", "delta"]
    assert window_proximity(terms, tokens_near, 10) > window_proximity(terms, tokens_far, 10)


def test_proximity_is_a_fraction_of_the_query() -> None:
    tokens = ["alpha", "filler", "beta", "filler", "gamma"]
    assert window_proximity(["alpha"], tokens, 10) == 1.0
    assert window_proximity(["alpha", "missing"], tokens, 10) == 0.5
    assert window_proximity(["nope", "missing"], tokens, 10) == 0.0


def test_proximity_handles_an_empty_query() -> None:
    assert window_proximity([], ["anything", "at", "all"], 10) == 0.0


def test_proximity_handles_a_degenerate_window() -> None:
    """`window` is a public argument; 0 or negative must not raise.

    With `while pos - positions[left] >= span` and a non-positive span, every
    occurrence is consumed on the first iteration and `positions[left]` walks off
    the end. Returning 0.0 keeps a misconfiguration from crashing a query.
    """
    tokens = ["a", "x", "b"]
    assert window_proximity(["a", "b"], tokens, 0) == 0.0
    assert window_proximity(["a", "b"], tokens, -5) == 0.0
    # A window of one token can only ever hold a single term.
    assert window_proximity(["a", "b"], tokens, 1) == 0.5


def test_length_floor_is_configurable_so_its_cost_can_be_measured() -> None:
    """`proximity_min_doc_tokens` exists so a guard's cost is a number, not a story.

    0 keeps the built-in three-window rule; a smaller value lets short documents
    earn the bonus. `bench.guard_attribution_probe` relies on this to measure
    what the guard is worth.
    """
    query = "alpha beta gamma delta epsilon"
    filler = " ".join(["filler"] * 20)
    # 4 gaps of 20 plus the 5 terms = 85 tokens: below the 120 floor, so the
    # default rule skips it entirely.
    short = f" {filler} ".join(query.split())
    assert len(short.split()) < 40 * 3
    docs = [("short", short), ("other", query + " " + " ".join(["filler"] * 60))]

    guarded = BM25(proximity_bonus=3.0, proximity_min_terms=5)
    guarded.index(docs)
    reduced = BM25(proximity_bonus=3.0, proximity_min_terms=5, proximity_min_doc_tokens=1)
    reduced.index(docs)
    # Both documents are scored with the floor lowered, and their boosting differs.
    assert guarded.search(query, top_k=2) != reduced.search(query, top_k=2)


def test_bonus_moves_a_concentrated_document_up() -> None:
    index = BM25(proximity_bonus=2.0, proximity_min_terms=2)
    index.index(
        [
            # Both documents contain every query term once and have the same
            # length -- above the three-window floor, or neither is scored.
            ("far", "alpha " + _doc("filler", 200) + " beta"),
            ("near", "alpha beta " + _doc("filler", 200)),
        ]
    )
    ranked = [mid for mid, _ in index.search("alpha beta", top_k=2)]
    assert ranked[0] == "near", ranked


def test_bonus_is_off_by_default() -> None:
    assert BM25().proximity_bonus == 0.0


def test_bonus_skips_documents_too_short_to_have_a_passage() -> None:
    """Under three windows the signal degenerates into coverage (D-042)."""
    short = " ".join(["alpha", "beta"] + ["x"] * 10)
    assert len(short.split()) < 40 * 3
    index = BM25(proximity_bonus=5.0, proximity_min_terms=2)
    index.index([("short", short), ("other", "nothing to see here")])
    with_bonus = dict(index.search("alpha beta", top_k=2))
    plain = BM25(proximity_min_terms=2)
    plain.index([("short", short), ("other", "nothing to see here")])
    assert with_bonus == dict(plain.search("alpha beta", top_k=2))


def test_bonus_skips_keyword_queries() -> None:
    """Two to four words is a lookup, not a question; measured harmful on the real store.

    Both documents clear the length floor, and the one whose terms are *apart* is
    inserted first. Without the term guard, proximity lifts the adjacent one over
    it; with the guard both keep BM25's order, which is the insertion order. That
    inversion is what makes this test able to fail -- an earlier version used a
    62-token body, so the length floor skipped both documents and deleting the
    term guard changed nothing.
    """
    body = _doc("filler", 200)
    # `apart` is inserted first, so plain BM25 ranks it first (same terms, same
    # length). Proximity would put `together` first, which is the point.
    docs = [
        ("apart", f"alpha {body} beta"),
        ("together", f"alpha beta {body}"),
    ]
    assert len(docs[0][1].split()) >= 40 * 3

    plain = BM25(proximity_min_terms=5)
    plain.index(docs)
    base = [mid for mid, _ in plain.search("alpha beta", top_k=2)]
    assert base[0] == "apart", base

    index = BM25(proximity_bonus=2.0)
    assert index.proximity_min_terms == 5
    index.index(docs)
    # Two terms is below the floor, so the guard keeps BM25's order exactly.
    assert index.search("alpha beta", top_k=2) == plain.search("alpha beta", top_k=2)


def test_top_k_returns_a_prefix_of_the_full_ranking() -> None:
    """`top_k` truncates the ranking; it must not reorder it.

    Documents clear the three-window floor or proximity never runs and the three
    alphas produce one identical ranking -- an earlier version of this test built
    35-69 token documents and proved nothing. The prefix property survives the
    removal of the pruning bounds: it is what any future pruning would have to
    preserve, so it stays as a guard on the shape of the result.
    """
    words = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
    pad = 200
    docs = [
        # Every query term, adjacent: proximity 1.0.
        ("d0", " ".join(words) + " " + _doc("filler", pad)),
        # Terms spread across the whole document: proximity well below 1.0.
        (
            "d1",
            "alpha "
            + _doc("filler", pad)
            + " beta "
            + _doc("filler", pad)
            + " gamma delta epsilon",
        ),
        # Half the terms, twice: lower BM25 could still be lifted by proximity.
        ("d2", "alpha beta " + _doc("filler", pad) + " alpha beta"),
        # One term only: proximity cannot exceed 1/6 however it is arranged.
        ("d3", "filler " + _doc("filler", pad) + " zeta"),
        ("d4", _doc("filler", pad) + " alpha beta gamma delta epsilon zeta"),
        ("d5", "gamma delta " + _doc("filler", pad) + " epsilon zeta"),
    ]

    for alpha in (0.5, 1.5, 3.0):
        deep = BM25(proximity_bonus=alpha, proximity_min_terms=2)
        deep.index(docs)
        full = [(mid, score) for mid, score in deep.search(" ".join(words), top_k=len(docs))]
        assert len(full) == len(docs), full
        for k in (1, 2, 3):
            shallow = BM25(proximity_bonus=alpha, proximity_min_terms=2)
            shallow.index(docs)
            got = [(mid, score) for mid, score in shallow.search(" ".join(words), top_k=k)]
            assert got == full[:k], (alpha, k, got, full[:k])


def test_a_tie_after_boosting_is_broken_by_insertion_order() -> None:
    """Equal boosted scores resolve by insertion order, not by document order.

    Two documents made to tie exactly after the boost: a higher pre-bonus score
    with weaker proximity, and a lower one with perfect proximity. The inputs to
    `_apply_proximity` are deliberately ordered so that **input order and
    insertion order disagree** -- scattered arrives first but was inserted
    second. Drop the insertion-order key from the sort and this returns the other
    document, so the assertion below is what pins the rule.
    """
    terms = ["alpha", "beta", "gamma", "delta", "epsilon"]
    alpha = 1.5
    pad = " ".join(["filler"] * 140)
    docs = [
        ("concentrated", "alpha beta gamma delta epsilon " + pad),
        ("scattered", "alpha " + pad + " beta gamma delta epsilon"),
    ]
    index = BM25(proximity_bonus=alpha, proximity_window=40, proximity_min_terms=5)
    index.index(docs)

    prox = [window_proximity(terms, seq, 40) for seq in index._seqs]  # noqa: SLF001
    assert prox[0] > prox[1], prox
    factor = [1.0 + alpha * p for p in prox]
    # Scattered keeps the higher pre-bonus score; concentrated ties it after the
    # boost. Scattered is listed first here, but was inserted second, so the tie
    # must go to concentrated -- insertion order, not input order.
    scat = factor[0]
    conc = scat * factor[1] / factor[0]
    ranked = [(1, scat), (0, conc)]

    got = [index._ids[idx] for idx, _ in index._apply_proximity(list(ranked), terms, 2)]  # noqa: SLF001
    assert got == ["concentrated", "scattered"], got
    assert [index._ids[idx] for idx, _ in index._apply_proximity(list(ranked), terms, 1)] == [  # noqa: SLF001
        "concentrated"
    ]


def test_concentration_can_invert_the_bm25_order() -> None:
    """A document that loses on BM25 must still win when it wins on concentration.

    `scattered` is shorter, so BM25 ranks it first (1.02 against 0.82). Its five
    terms are 30 filler tokens apart, so proximity caps at 0.40, while
    `concentrated` keeps them adjacent and scores 1.00. At alpha 3 the order
    inverts. This is the signal doing its whole job; without the inversion the
    rest of the file measures nothing.

    Fixture chosen by `bench/proximity_fixture_probe.py`, which prints the
    scores -- a document containing the query contiguously has proximity 1.00
    however long it is elsewhere, so an earlier version of this test had no
    inversion to measure.
    """
    query = "alpha beta gamma delta epsilon"
    filler = " ".join(["filler"] * 30)
    scattered = f" {filler} ".join(query.split())
    docs = [
        ("scattered", scattered),
        ("concentrated", query + " " + " ".join(["filler"] * 200)),
    ]

    plain = BM25(proximity_min_terms=5)
    plain.index(docs)
    assert [mid for mid, _ in plain.search(query, top_k=1)] == ["scattered"]

    index = BM25(proximity_bonus=3.0, proximity_min_terms=5)
    index.index(docs)
    full = [mid for mid, _ in index.search(query, top_k=len(docs))]
    assert full[0] == "concentrated", full
    for k in (1, 2):
        shallow = BM25(proximity_bonus=3.0, proximity_min_terms=5)
        shallow.index(docs)
        got = [mid for mid, _ in shallow.search(query, top_k=k)]
        assert got == full[:k], (k, got, full[:k])


def test_bonus_raised_after_indexing_degrades_instead_of_raising() -> None:
    """`_seqs` is only built when the bonus was on at index time.

    A caller that flips the attribute afterwards used to reach `self._seqs[idx]`
    with nothing there and get IndexError out of a read. Falling back to plain
    BM25 is the short degradation path; a crash in `search` is not.
    """
    query = "alpha beta gamma delta epsilon"
    pad = " ".join(["filler"] * 200)
    docs = [
        ("concentrated", f"{query} {pad}"),
        ("scattered", "alpha " + pad + " beta gamma delta epsilon"),
    ]
    index = BM25(proximity_min_terms=5)
    index.index(docs)
    assert index._seqs == []  # noqa: SLF001
    plain = index.search(query, top_k=2)

    index.proximity_bonus = 1.5
    assert index.search(query, top_k=2) == plain


def test_bonus_on_at_index_time_produces_the_bonus() -> None:
    """The mirror of the guard above: the honest path must still apply it."""
    query = "alpha beta gamma delta epsilon"
    filler = " ".join(["filler"] * 30)
    docs = [
        ("scattered", f" {filler} ".join(query.split())),
        ("concentrated", f"{query} " + " ".join(["filler"] * 200)),
    ]
    index = BM25(proximity_bonus=3.0, proximity_min_terms=5)
    index.index(docs)
    assert len(index._seqs) == len(docs)  # noqa: SLF001
    assert index.search(query, top_k=1)[0][0] == "concentrated"


def test_stable_across_repeated_calls() -> None:
    docs = [(f"d{i}", f"alpha beta {' '.join(['filler'] * (200 + i))}") for i in range(8)]
    first = None
    for _ in range(3):
        index = BM25(proximity_bonus=1.5, proximity_min_terms=2)
        index.index(docs)
        got = [mid for mid, _ in index.search("alpha beta", top_k=8)]
        if first is None:
            first = got
        assert got == first


def test_chinese_has_no_proximity_terms() -> None:
    """A Chinese query has no ASCII words left, so the signal never fires (D-042).

    Both documents are padded past the length floor, so the only thing keeping
    the ranking identical is the ASCII filter on the query. Remove that filter
    and the Chinese terms join the window, the bonus applies, and the two
    rankings diverge -- an earlier version used ~17-token documents, where the
    floor did the skipping and the filter was untested.
    """
    padding = "补充说明" * 40  # ~160 CJK characters, ~320 index bigrams
    docs = [
        ("a", f"中文查询搜不到记忆，因为正则不含汉字。{padding}"),
        ("b", f"中文查询失败。过滤阶段把整句话变成了一个空列表。{padding}"),
    ]
    query = "中文查询为什么搜不到"

    plain = BM25(proximity_min_terms=2)
    plain.index(docs)
    base = plain.search(query, top_k=2)

    # The documents must clear the floor, or removing the filter proves nothing.
    with_bonus = BM25(proximity_bonus=2.0, proximity_min_terms=2)
    with_bonus.index(docs)
    assert all(len(seq) >= 40 * 3 for seq in with_bonus._seqs), [len(s) for s in with_bonus._seqs]  # noqa: SLF001
    # No ASCII term survives the filter, so the signal cannot fire.
    assert with_bonus.search(query, top_k=2) == base


def test_presence_shortcut_agrees_with_the_window_arithmetic() -> None:
    """Documents holding zero or one query term skip the scan; their scores must not move.

    ``_apply_proximity`` classifies each candidate from its term multiset first:
    no query term present -> proximity 0.0, exactly one -> 1/len(q_distinct),
    and only two or more reach ``window_proximity``. The expected value here is
    computed with ``window_proximity`` itself, the slow way the shortcut replaced,
    so a wrong classification shows up as a changed score (D-072).
    """
    terms = ["alpha", "beta", "gamma", "delta", "epsilon"]
    alpha = 1.5
    pad = _doc("filler", 130)
    docs = [
        ("none", f"zeta eta theta {pad}"),
        ("one", f"alpha {pad}"),
        ("two", f"alpha beta {pad}"),
        ("all", f"alpha beta gamma delta epsilon {pad}"),
    ]
    index = BM25(proximity_bonus=alpha, proximity_window=40, proximity_min_terms=5)
    index.index(docs)
    ranked = [(i, 1.0 + 0.1 * i) for i in range(len(docs))]

    got = dict(index._apply_proximity(list(ranked), terms, len(docs)))  # noqa: SLF001
    factors = []
    for idx, score in ranked:
        expected = score * (1.0 + alpha * window_proximity(terms, index._seqs[idx], 40))  # noqa: SLF001
        assert got[idx] == expected, (docs[idx][0], got[idx], expected)
        factors.append(got[idx] / score)
    # The three branches really are exercised: none -> unchanged, one -> 1/5, more -> scan.
    assert factors[0] == 1.0
    assert factors[1] == 1.0 + alpha * (1.0 / len(terms))
    assert factors[2] > factors[1] and factors[3] > factors[2]


def test_window_scan_is_skipped_unless_two_terms_are_present(monkeypatch) -> None:
    """Counting calls is the only way to see the shortcut: the scores are identical either way.

    Two of the four documents hold fewer than two distinct query terms, so the
    scan may run twice. Without the presence classification it runs on all
    four -- the old code scanned a document with none of the query's terms in
    it just to return 0.0.
    """
    terms = ["alpha", "beta", "gamma", "delta", "epsilon"]
    pad = _doc("filler", 130)
    docs = [
        ("none", f"zeta {pad}"),
        ("one", f"alpha {pad}"),
        ("two", f"alpha beta {pad}"),
        ("all", f"alpha beta gamma delta epsilon {pad}"),
    ]
    index = BM25(proximity_bonus=1.5, proximity_window=40, proximity_min_terms=5)
    index.index(docs)
    ranked = [(i, 1.0 + 0.1 * i) for i in range(len(docs))]

    tokenize_module = importlib.import_module("brain4agent.tokenize")
    real = tokenize_module.window_proximity
    calls: list[int] = []

    def spy(q_terms, tokens, window=40):
        calls.append(len(tokens))
        return real(q_terms, tokens, window)

    monkeypatch.setattr(tokenize_module, "window_proximity", spy)
    index._apply_proximity(list(ranked), terms, len(docs))  # noqa: SLF001
    assert len(calls) == 2


def test_empty_query_terms_leave_scores_unchanged() -> None:
    """``proximity_min_terms=0`` lets a query with no ASCII terms reach the re-rank.

    ``q_distinct`` is then empty: every document holds zero of its terms, so the
    old code got 0.0 from ``window_proximity`` and kept every score. The presence
    shortcut must keep that behaviour rather than divide by zero.
    """
    docs = [
        ("a", "数据库部署目录 " + "缓存配置服务 " * 20),
        ("b", "数据库查询接口 " + "缓存配置服务 " * 20),
    ]
    query = "数据库查询"
    with_bonus = BM25(proximity_bonus=2.0, proximity_min_terms=0)
    with_bonus.index(docs)
    plain = BM25(proximity_bonus=0.0, proximity_min_terms=0)
    plain.index(docs)
    assert with_bonus.search(query, top_k=2) == plain.search(query, top_k=2)
    # Direct call: no query terms -> every score kept, ties broken by insertion order.
    got = with_bonus._apply_proximity([(1, 1.0), (0, 1.0), (0, 2.0)], [], 3)  # noqa: SLF001
    assert got == [(0, 2.0), (0, 1.0), (1, 1.0)]


def test_presence_shortcut_keeps_scores_when_the_window_is_disabled() -> None:
    """A window below one makes ``window_proximity`` return 0.0 for every document.

    The one-term shortcut must not turn into a ``1 / n`` boost there. It did in
    the first presence-shortcut commit: the single-term branch ran before anything
    asked whether the window was usable, so ``proximity_window=0`` changed the
    score of a document holding one query term (D-073). The zero, one and
    two-plus branches are all checked against the window arithmetic.
    """
    terms = ["alpha", "beta", "gamma", "delta", "epsilon"]
    alpha = 1.5
    pad = _doc("filler", 130)
    docs = [
        ("one", f"alpha {pad}"),
        ("two", f"alpha beta {pad}"),
        ("all", f"alpha beta gamma delta epsilon {pad}"),
    ]
    ranked = [(i, 1.0 + 0.1 * i) for i in range(len(docs))]
    for window in (0, -1):
        index = BM25(
            proximity_bonus=alpha,
            proximity_window=window,
            proximity_min_terms=5,
            proximity_min_doc_tokens=1,
        )
        index.index(docs)
        got = dict(index._apply_proximity(list(ranked), terms, len(docs)))  # noqa: SLF001
        for idx, score in ranked:
            expected = score * (
                1.0 + alpha * window_proximity(terms, index._seqs[idx], window)  # noqa: SLF001
            )
            assert got[idx] == expected, (window, docs[idx][0], got[idx], expected)
        # The one-term document is the branch that used to move; it must be unchanged.
        assert got[0] == ranked[0][1]


def test_candidate_filter_skips_the_scan_without_moving_kept_scores(monkeypatch) -> None:
    """An excluded candidate must not be scanned, and kept scores must not change (D-074).

    ``candidate_filter`` runs before scoring and before the proximity re-rank. The
    unfiltered result minus the excluded id is the reference: same ids, same order,
    same floats. The spy also pins who paid for the window scan: only the kept
    long document with two or more query terms, never the excluded twin.
    """
    terms = ["alpha", "beta", "gamma", "delta", "epsilon"]
    pad = _doc("filler", 130)
    docs = [
        ("keep-none", f"zeta {pad}"),
        ("keep-one", f"alpha {pad}"),
        ("keep-many", f"alpha beta gamma delta epsilon {pad}"),
        ("drop-many", f"alpha beta gamma delta epsilon {pad}"),
    ]
    reference = BM25(proximity_bonus=1.5, proximity_min_terms=5)
    reference.index(docs)
    index = BM25(proximity_bonus=1.5, proximity_min_terms=5)
    index.index(docs)
    tokenize_module = importlib.import_module("brain4agent.tokenize")
    real = tokenize_module.window_proximity
    scanned: list[int] = []

    def spy(q_terms, tokens, window=40):
        scanned.append(len(tokens))
        return real(q_terms, tokens, window)

    monkeypatch.setattr(tokenize_module, "window_proximity", spy)
    query = " ".join(terms)
    everything = reference.search(query, top_k=len(docs))
    scanned.clear()
    asked: list[str] = []

    def allow(mid: str) -> bool:
        asked.append(mid)
        return mid != "drop-many"

    kept = index.search(query, top_k=len(docs), candidate_filter=allow)
    assert kept == [(mid, score) for mid, score in everything if mid != "drop-many"]
    # keep-none holds no query term, so the ranker never asks about it.
    assert "keep-none" not in asked
    assert "drop-many" in asked
    # Only keep-many has >= 2 query terms and clears the three-window floor.
    assert scanned == [len(index._seqs[2])]  # noqa: SLF001


def test_tag_filter_reaches_the_candidate_predicate(monkeypatch, tmp_path: Path) -> None:
    """The store hands its visibility rules to the ranker before the re-rank (D-074).

    Two identical long sessions differ only by tag. A search for one scope must
    return one session and must proximity-scan that one session's tokens only;
    the same query without a scope scans both.
    """
    pad = _doc("filler", 130)
    body = f"alpha beta gamma delta epsilon {pad}"
    with MemoryStore(tmp_path / "p.db") as store:
        store.add(body, session_id="keep", tags=("scope:a",))
        store.add(body, session_id="drop", tags=("scope:b",))
        tokenize_module = importlib.import_module("brain4agent.tokenize")
        real = tokenize_module.window_proximity
        scanned: list[int] = []

        def spy(q_terms, tokens, window=40):
            scanned.append(len(tokens))
            return real(q_terms, tokens, window)

        monkeypatch.setattr(tokenize_module, "window_proximity", spy)
        real_positions = tokenize_module._window_proximity_from_positions  # noqa: SLF001

        def spy_positions(positions, terms, window=40):
            scanned.append(sum(len(v) for v in positions.values()))
            return real_positions(positions, terms, window)

        monkeypatch.setattr(tokenize_module, "_window_proximity_from_positions", spy_positions)
        query = "alpha beta gamma delta epsilon"
        scoped = store.search(query, top_k=5, tags=["scope:a"])
        assert [e.session_id for e in scoped.evidence] == ["keep"]
        assert len(scanned) == 1
        scanned.clear()
        everything = store.search(query, top_k=5)
        assert len(everything.evidence) == 2
        assert len(scanned) == 2


def test_position_table_proximity_agrees_with_the_token_scan() -> None:
    """The cached position table answers exactly what ``window_proximity`` answers (D-076)."""
    rng = random.Random(76)
    vocab = ["alpha", "beta", "gamma", "delta", "epsilon", "filler"]
    for _ in range(200):
        tokens = [rng.choice(vocab) for _ in range(rng.randint(0, 80))]
        terms = rng.sample(vocab, rng.randint(0, 6))
        window = rng.choice([-1, 0, 1, 5, 40])
        positions: dict[str, list[int]] = {}
        for pos, token in enumerate(tokens):
            positions.setdefault(token, []).append(pos)
        expected = window_proximity(terms, tokens, window)
        assert _window_proximity_from_positions(positions, terms, window) == expected


def test_position_cache_is_built_on_the_second_scan() -> None:
    """One-off scans use the token walk and allocate nothing; the second builds the table."""
    terms = ["alpha", "beta", "gamma", "delta", "epsilon"]
    pad = _doc("filler", 130)
    docs = [
        ("a", f"alpha beta gamma delta epsilon {pad}"),
        ("b", f"beta alpha {pad}"),
    ]
    index = BM25(proximity_bonus=1.5, proximity_min_terms=5)
    index.index(docs)
    query = " ".join(terms)
    first = index.search(query, top_k=2)
    # Both documents clear the three-window floor and hold two or more query terms,
    # so both were scanned -- but only marked as scanned, not indexed.
    assert index._pos_scanned == bytearray([1, 1])  # noqa: SLF001
    assert index._pos == {}  # noqa: SLF001
    second = index.search(query, top_k=2)
    assert second == first
    assert set(index._pos) == {0, 1}  # noqa: SLF001
    assert index._pos_tokens == sum(len(seq) for seq in index._seqs)  # noqa: SLF001
    assert index.search(query, top_k=2) == first


def test_position_cache_follows_set_document_and_add_document() -> None:
    """Rewriting a document invalidates its table; appending one leaves the others alone."""
    terms = ["alpha", "beta", "gamma", "delta", "epsilon"]
    pad = _doc("filler", 130)
    docs = [
        ("a", f"alpha beta gamma delta epsilon {pad}"),
        ("b", f"beta alpha {pad}"),
    ]
    index = BM25(proximity_bonus=1.5, proximity_min_terms=5)
    index.index(docs)
    query = " ".join(terms)
    index.search(query, top_k=2)
    index.search(query, top_k=2)
    assert index._pos  # noqa: SLF001

    index.set_document("a", index.index_fn(f"zeta {pad}"))
    assert index._pos == {}  # noqa: SLF001
    assert index._pos_scanned[0] == 0  # noqa: SLF001
    rewritten = index.search(query, top_k=3)
    assert [mid for mid, _ in rewritten] == ["b"]
    assert index.search(query, top_k=3) == rewritten
    assert set(index._pos) == {1}  # noqa: SLF001

    index.add_document("c", index.index_fn(f"gamma epsilon alpha {pad}"))
    assert len(index._pos_scanned) == index._n  # noqa: SLF001
    appended = index.search(query, top_k=3)
    assert appended == index.search(query, top_k=3)
    fresh = BM25(proximity_bonus=1.5, proximity_min_terms=5)
    fresh.index(
        [
            ("a", f"zeta {pad}"),
            ("b", f"beta alpha {pad}"),
            ("c", f"gamma epsilon alpha {pad}"),
        ]
    )
    assert appended == fresh.search(query, top_k=3)


def test_position_cache_stays_within_its_token_budget(monkeypatch) -> None:
    """The lazy tables are bounded, and a document larger than the budget is not cached."""
    tokenize_module = importlib.import_module("brain4agent.tokenize")
    terms = ["alpha", "beta", "gamma", "delta", "epsilon"]
    pad = _doc("filler", 130)
    docs = [
        ("a", f"alpha beta gamma delta epsilon {pad}"),
        ("b", f"beta alpha {pad}"),
        ("c", f"gamma epsilon alpha {pad}"),
    ]
    query = " ".join(terms)
    monkeypatch.setattr(tokenize_module, "POSITION_CACHE_MAX_TOKENS", 300)
    index = BM25(proximity_bonus=1.5, proximity_min_terms=5)
    index.index(docs)
    first = index.search(query, top_k=3)
    assert index.search(query, top_k=3) == first
    assert index._pos_tokens <= 300  # noqa: SLF001
    assert index._pos_tokens == sum(len(index._seqs[i]) for i in index._pos)  # noqa: SLF001

    monkeypatch.setattr(tokenize_module, "POSITION_CACHE_MAX_TOKENS", 50)
    small = BM25(proximity_bonus=1.5, proximity_min_terms=5)
    small.index(docs)
    small.search(query, top_k=3)
    small.search(query, top_k=3)
    # Every document is longer than 50 tokens, so none is cached and every scan
    # still answers from the token walk.
    assert small._pos == {}  # noqa: SLF001
    assert small.search(query, top_k=3) == first
