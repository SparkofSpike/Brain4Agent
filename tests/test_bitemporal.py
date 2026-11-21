"""Validity windows: a memory is true between two instants, not forever.

The competitor framing this answers (Graphiti/Zep): *facts have validity
windows; when information changes, old facts are invalidated, not deleted*.
Supersession already did the "invalidated, not deleted" half -- a replaced
memory stays in the database and stays out of the results. What it did not do
is answer a question asked in the past tense.

Asking "what was the deploy target in March" against a store where the answer
changed in June returned June's answer. That is not a ranking problem, so no
amount of tuning fixes it: the row that held March's answer is withheld from
every search by design.

Written before the implementation, so each case was observed failing first.
"""

from __future__ import annotations

import sqlite3
import tempfile
from pathlib import Path

import pytest

from brain4agent import MemoryStore


@pytest.fixture()
def store():
    with tempfile.TemporaryDirectory() as tmp, MemoryStore(Path(tmp) / "brain.db") as s:
        yield s


def _results(store: MemoryStore, query: str, **kwargs) -> list[str]:
    return [e.memory.content for e in store.search(query, **kwargs).evidence]


class TestTheWindowOnWrite:
    """Every memory has one, even when the caller never mentions time."""

    def test_a_new_memory_starts_when_it_was_written(self, store: MemoryStore) -> None:
        mid = store.add("deploy target is 192.0.2.10", session_id="s1")
        mem = store.memory(mid)
        assert mem is not None
        assert mem.valid_from == mem.created_at
        assert mem.valid_to is None

    def test_the_caller_can_backdate_a_memory(self, store: MemoryStore) -> None:
        """Recording what was true last quarter is not the same as learning it now."""
        mid = store.add("deploy target is 192.0.2.10", session_id="s1", valid_from="2026-01-15")
        mem = store.memory(mid)
        assert mem is not None
        # Normalised to a UTC instant, because a bare date and an ISO timestamp
        # do not compare as strings in the order a human means.
        assert mem.valid_from == "2026-01-15T00:00:00+00:00"
        assert mem.created_at != mem.valid_from

    def test_a_bare_date_timestamp_is_normalised(self, store: MemoryStore) -> None:
        mid = store.add("deploy target is 192.0.2.10", session_id="s1", timestamp="2026-01-15")
        mem = store.memory(mid)
        assert mem is not None
        assert mem.valid_from == "2026-01-15T00:00:00+00:00"

    def test_a_non_instant_valid_from_is_refused(self, store: MemoryStore) -> None:
        with pytest.raises(ValueError):
            store.add("deploy target is 192.0.2.10", session_id="s1", valid_from="last tuesday")


class TestTheWindowOnLink:
    """Linking a correction closes the old window at the replacement's start."""

    def test_supersede_ends_the_old_window_where_the_new_one_begins(
        self, store: MemoryStore
    ) -> None:
        old = store.add("deploy target is 192.0.2.10", session_id="old", valid_from="2026-01-15")
        new = store.add("deploy moved to 198.51.100.7", session_id="new", valid_from="2026-06-01")
        assert store.supersede(old, new) is True
        old_mem = store.memory(old)
        new_mem = store.memory(new)
        assert old_mem is not None and new_mem is not None
        # Not "now": the instant the replacement took effect is the instant the
        # old fact stopped being true. A backdated correction must not leave the
        # old fact alive for months it was already wrong.
        assert old_mem.valid_to == new_mem.valid_from
        assert new_mem.valid_to is None

    def test_an_explicit_valid_to_wins(self, store: MemoryStore) -> None:
        """When the change was decided is not always when it was announced."""
        old = store.add("deploy target is 192.0.2.10", session_id="old", valid_from="2026-01-15")
        new = store.add("deploy moved to 198.51.100.7", session_id="new", valid_from="2026-06-01")
        assert store.supersede(old, new, valid_to="2026-04-01") is True
        old_mem = store.memory(old)
        assert old_mem is not None
        assert old_mem.valid_to == "2026-04-01T00:00:00+00:00"

    def test_a_window_that_ends_before_it_starts_is_refused(self, store: MemoryStore) -> None:
        old = store.add("deploy target is 192.0.2.10", session_id="old", valid_from="2026-01-15")
        new = store.add("deploy moved to 198.51.100.7", session_id="new", valid_from="2026-03-01")
        with pytest.raises(ValueError):
            store.supersede(old, new, valid_to="2026-01-01")

    def test_unsupersede_reopens_the_window(self, store: MemoryStore) -> None:
        old = store.add("deploy target is 192.0.2.10", session_id="old", valid_from="2026-01-15")
        new = store.add("deploy moved to 198.51.100.7", session_id="new", valid_from="2026-06-01")
        store.supersede(old, new)
        assert store.unsupersede(old) is True
        old_mem = store.memory(old)
        assert old_mem is not None
        assert old_mem.valid_to is None
        assert old_mem.superseded_by is None

    def test_a_belief_window_that_ends_before_it_starts_is_refused(
        self, store: MemoryStore
    ) -> None:
        """The transaction axis gets the same inverted-window check as the valid one.

        `supersede` refuses a `valid_to` earlier than `valid_from` because that
        window "describes nothing, and would make the memory invisible under
        every `as_of` including its own era". The transaction axis is built the
        same way and needs the same guard: a replacement recorded *before* the
        fact it replaces was recorded produces `[2026-08-01, 2026-02-01)`, which
        is empty, so the old belief answers no `known_as_of` at all -- not even
        the instant it was held.
        """
        old = store.add(
            "deploy target is 192.0.2.10",
            session_id="old",
            valid_from="2026-01-01",
            known_from="2026-08-01",
        )
        new = store.add(
            "deploy moved to 198.51.100.7",
            session_id="new",
            valid_from="2026-03-01",
            known_from="2026-02-01",
        )
        with pytest.raises(ValueError):
            store.supersede(old, new)

    def test_an_explicit_known_to_that_inverts_the_belief_is_refused(
        self, store: MemoryStore
    ) -> None:
        old = store.add(
            "deploy target is 192.0.2.10",
            session_id="old",
            valid_from="2026-01-01",
            known_from="2026-06-01",
        )
        new = store.add(
            "deploy moved to 198.51.100.7",
            session_id="new",
            valid_from="2026-03-01",
            known_from="2026-09-01",
        )
        with pytest.raises(ValueError):
            store.supersede(old, new, known_to="2026-05-01")


class TestAsOf:
    """The read that the windows exist for."""

    def test_a_past_question_gets_the_answer_of_that_time(self, store: MemoryStore) -> None:
        old = store.add("deploy target is 192.0.2.10", session_id="old", valid_from="2026-01-15")
        new = store.add("deploy moved to 198.51.100.7", session_id="new", valid_from="2026-06-01")
        store.supersede(old, new)

        march = _results(store, "deploy target", as_of="2026-03-01")
        assert march == ["deploy target is 192.0.2.10"], march

        september = _results(store, "deploy target", as_of="2026-09-01")
        assert september == ["deploy moved to 198.51.100.7"], september

    def test_a_past_question_never_sees_the_future(self, store: MemoryStore) -> None:
        """The whole point: a query dated March cannot return June's answer."""
        old = store.add("deploy target is 192.0.2.10", session_id="old", valid_from="2026-01-15")
        new = store.add("deploy moved to 198.51.100.7", session_id="new", valid_from="2026-06-01")
        store.supersede(old, new)
        march = _results(store, "deploy target", as_of="2026-03-01")
        assert "deploy moved to 198.51.100.7" not in march

    def test_a_question_before_anything_was_known_returns_nothing(self, store: MemoryStore) -> None:
        store.add("deploy target is 192.0.2.10", session_id="old", valid_from="2026-01-15")
        result = store.search("deploy target", as_of="2025-06-01")
        assert result.evidence == []
        # An empty result still has to explain itself rather than raise, and the
        # explanation has to say the right thing: the corpus *does* hold these
        # words, so corpus_missing is empty. What is empty is that era -- which
        # is what term_frequencies reports as 0. Reporting corpus_missing here
        # would tell the caller the concept was never written down, when the
        # truth is it had not been written down *yet* (D-018's failure class).
        assert result.corpus_missing == []
        assert result.term_frequencies == {"deploy": 0, "target": 0}, result.term_frequencies
        assert result.sessions_searched >= 1

    def test_the_window_is_half_open_at_the_end(self, store: MemoryStore) -> None:
        """At the instant of replacement exactly one memory is current."""
        old = store.add("deploy target is 192.0.2.10", session_id="old", valid_from="2026-01-15")
        new = store.add("deploy moved to 198.51.100.7", session_id="new", valid_from="2026-06-01")
        store.supersede(old, new)
        at_the_switch = _results(store, "deploy target", as_of="2026-06-01")
        assert at_the_switch == ["deploy moved to 198.51.100.7"], at_the_switch

    def test_the_window_is_closed_at_the_start(self, store: MemoryStore) -> None:
        store.add("deploy target is 192.0.2.10", session_id="old", valid_from="2026-01-15")
        assert _results(store, "deploy target", as_of="2026-01-15") == [
            "deploy target is 192.0.2.10"
        ]

    def test_a_chain_answers_each_era(self, store: MemoryStore) -> None:
        a = store.add("deploy target is 192.0.2.10", session_id="a", valid_from="2026-01-15")
        b = store.add("deploy moved to 198.51.100.7", session_id="b", valid_from="2026-03-01")
        c = store.add("deploy moved to 203.0.113.9", session_id="c", valid_from="2026-07-01")
        assert store.supersede(a, b) is True
        assert store.supersede(b, c) is True

        assert _results(store, "deploy", as_of="2026-02-01") == ["deploy target is 192.0.2.10"]
        assert _results(store, "deploy", as_of="2026-05-01") == ["deploy moved to 198.51.100.7"]
        assert _results(store, "deploy", as_of="2026-09-01") == ["deploy moved to 203.0.113.9"]

    def test_as_of_composes_with_scope(self, store: MemoryStore) -> None:
        old = store.add(
            "deploy target is 192.0.2.10",
            session_id="old",
            tags=["scope:infra"],
            valid_from="2026-01-15",
        )
        new = store.add(
            "deploy moved to 198.51.100.7",
            session_id="new",
            tags=["scope:infra"],
            valid_from="2026-06-01",
        )
        store.supersede(old, new)
        assert _results(store, "deploy", as_of="2026-03-01", tags=["scope:infra"]) == [
            "deploy target is 192.0.2.10"
        ]
        assert _results(store, "deploy", as_of="2026-03-01", tags=["scope:billing"]) == []

    def test_as_of_supersedes_the_supersession_filter(self, store: MemoryStore) -> None:
        """``include_superseded`` is about now; ``as_of`` is about a window.

        With a date given, the window decides visibility alone -- passing
        ``include_superseded`` must not widen the answer to every era at once.
        """
        old = store.add("deploy target is 192.0.2.10", session_id="old", valid_from="2026-01-15")
        new = store.add("deploy moved to 198.51.100.7", session_id="new", valid_from="2026-06-01")
        store.supersede(old, new)
        both = _results(store, "deploy", as_of="2026-03-01", include_superseded=True)
        assert both == ["deploy target is 192.0.2.10"], both

    def test_expand_refs_respects_the_window_it_is_asked_about(self, store: MemoryStore) -> None:
        """A ref is a pointer, not a promise that its target was true then.

        ``test_no_as_of_keeps_the_current_behaviour`` covers the hits; this
        covers the memories pulled in *through* a hit. Without the date on that
        expansion path two opposite bugs appear at once: the ref that is inside
        the window gets dropped (it is superseded *now*, so the now-rule hides
        it), and the ref that is only true later gets leaked in (it is not
        superseded yet, so the now-rule admits it). One read, two directions.
        """
        hub = store.add("deploy runbook lives here", session_id="hub", valid_from="2026-01-15")
        before = store.add("deploy target is 192.0.2.10", session_id="old", valid_from="2026-01-15")
        after = store.add("deploy moved to 198.51.100.7", session_id="new", valid_from="2026-06-01")
        store.link(hub, [before, after])
        store.supersede(before, after)

        # "runbook" matches only the hub, so both refs arrive by expansion and
        # the assertion is about the window, not about ranking.
        march = _results(store, "runbook", as_of="2026-03-01", expand_refs=True)
        assert march == ["deploy runbook lives here", "deploy target is 192.0.2.10"], march

        september = _results(store, "runbook", as_of="2026-09-01", expand_refs=True)
        assert september == [
            "deploy runbook lives here",
            "deploy moved to 198.51.100.7",
        ], september

    def test_expand_refs_respects_the_belief_it_is_asked_about(self, store: MemoryStore) -> None:
        """The expansion path must honour the transaction axis, not only validity.

        D-047 had to build its refs case twice: the first draft passed 476 tests
        with the `as_of` guard removed, because refs are expanded *after*
        ranking, so no ordinary query ever arrives through that path. This is
        the same guard on the other axis, and it is the same hazard: without the
        date on `_with_refs`, the belief that was held in July is dropped and the
        correction nobody had heard of yet leaks in.

        Both directions are asserted because one read produces them together.
        """
        hub = store.add(
            "deploy runbook lives here",
            session_id="hub",
            valid_from="2026-01-15",
            known_from="2026-01-15",
        )
        before = store.add(
            "deploy target is 192.0.2.10",
            session_id="old",
            valid_from="2026-01-15",
            known_from="2026-01-15",
        )
        after = store.add(
            "deploy moved to 198.51.100.7",
            session_id="new",
            valid_from="2026-06-01",
            known_from="2026-08-10",
        )
        store.link(hub, [before, after])
        store.supersede(before, after)

        # "runbook" matches only the hub, so both refs arrive by expansion and
        # the assertion is about the axis, not about ranking.
        july = _results(store, "runbook", known_as_of="2026-07-01", expand_refs=True)
        assert july == [
            "deploy runbook lives here",
            "deploy target is 192.0.2.10",
        ], july

        september = _results(store, "runbook", known_as_of="2026-09-01", expand_refs=True)
        assert september == [
            "deploy runbook lives here",
            "deploy moved to 198.51.100.7",
        ], september

        # Both axes at once, in the two directions that disagree: true-then but
        # not believed-then drops the ref, and believed-then but not true-then
        # drops it too. A single-axis guard cannot tell these apart.
        true_then_believed_now = _results(
            store,
            "runbook",
            as_of="2026-03-01",
            known_as_of="2026-09-01",
            expand_refs=True,
        )
        assert true_then_believed_now == ["deploy runbook lives here"], true_then_believed_now

        believed_then_not_true_then = _results(
            store,
            "runbook",
            as_of="2026-09-01",
            known_as_of="2026-07-01",
            expand_refs=True,
        )
        assert believed_then_not_true_then == ["deploy runbook lives here"], (
            believed_then_not_true_then
        )

    def test_no_as_of_keeps_the_current_behaviour(self, store: MemoryStore) -> None:
        """The default read must be untouched: this is the published baseline."""
        old = store.add("deploy target is 192.0.2.10", session_id="old", valid_from="2026-01-15")
        new = store.add("deploy moved to 198.51.100.7", session_id="new", valid_from="2026-06-01")
        store.supersede(old, new)
        assert _results(store, "deploy target") == ["deploy moved to 198.51.100.7"]


class TestExistingDatabases:
    """A store written before this feature must open and answer as it did."""

    def test_old_rows_gain_a_window_at_their_own_timestamp(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "brain.db"
            db = sqlite3.connect(str(path))
            db.executescript(
                """
                CREATE TABLE memories (
                    id TEXT PRIMARY KEY, session_id TEXT NOT NULL, role TEXT NOT NULL,
                    content TEXT NOT NULL, created_at TEXT NOT NULL,
                    tokens TEXT NOT NULL DEFAULT '', kind TEXT NOT NULL DEFAULT 'raw',
                    importance REAL NOT NULL DEFAULT 0.5,
                    entities TEXT NOT NULL DEFAULT '', source_text TEXT,
                    tags TEXT NOT NULL DEFAULT '', superseded_by TEXT,
                    refs TEXT NOT NULL DEFAULT '',
                    fingerprint INTEGER NOT NULL DEFAULT 0,
                    accesses INTEGER NOT NULL DEFAULT 0,
                    weight REAL NOT NULL DEFAULT 0.5
                );
                """
            )
            db.execute(
                "INSERT INTO memories (id, session_id, role, content, created_at)"
                " VALUES ('oldrow', 's1', 'user', 'deploy target is 192.0.2.10',"
                " '2026-01-15T09:00:00+00:00')"
            )
            db.commit()
            db.close()

            with MemoryStore(path) as store:
                mem = store.memory("oldrow")
                assert mem is not None
                # The window opens where the row already said it was written.
                assert mem.valid_from == "2026-01-15T09:00:00+00:00"
                assert mem.valid_to is None
                assert _results(store, "deploy", as_of="2026-02-01") == [
                    "deploy target is 192.0.2.10"
                ]

    def test_an_unparseable_timestamp_does_not_hide_the_memory(self) -> None:
        """A corrupt timestamp must cost precision, never the answer.

        Existing stores may hold timestamps a caller wrote by hand. Refusing to
        return those memories under ``as_of`` would turn a formatting mistake
        into data loss, which is the one failure this project refuses.
        """
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "brain.db"
            with MemoryStore(path) as store:
                mid = store.add("deploy target is 192.0.2.10", session_id="s1")
                store._db.execute(
                    "UPDATE memories SET created_at = ?, valid_from = ? WHERE id = ?",
                    ("yesterday-ish", "yesterday-ish", mid),
                )
                store._db.commit()
                store.refresh()
                assert "deploy target is 192.0.2.10" in _results(
                    store, "deploy", as_of="2026-05-01"
                )


class TestTheTwoViewsAgree:
    """``_by_id`` and ``_by_session`` must not drift apart.

    Both are built from the same ``Memory`` instance during ``_reload`` and
    ``add``, so a row has exactly one correct value at any instant. Every
    in-place patch, however, replaced only the ``_by_id`` entry: the two maps
    then held two different objects and disagreed forever, because
    ``reinforce`` never sets ``_dirty`` and ``session()`` never refreshed.

    Found by the CLI printing "now ends at None" right after ``supersede``
    reported closing a window. The database was right the whole time; only the
    second map was stale, so a search was correct and a session read was not.
    """

    def test_supersede_is_visible_through_the_session_view(self) -> None:
        with (
            tempfile.TemporaryDirectory() as tmp,
            MemoryStore(Path(tmp) / "brain.db") as store,
        ):
            old = store.add("deploy target is 192.0.2.10", session_id="s1", valid_from="2026-01-15")
            new = store.add(
                "deploy moved to 198.51.100.7", session_id="s2", valid_from="2026-06-01"
            )
            assert store.supersede(old, new) is True
            assert store.session("s1")[0].valid_to == "2026-06-01T00:00:00+00:00"
            assert store.session("s1")[0].superseded_by == new

    def test_unsupersede_is_visible_through_the_session_view(self) -> None:
        with (
            tempfile.TemporaryDirectory() as tmp,
            MemoryStore(Path(tmp) / "brain.db") as store,
        ):
            old = store.add("deploy is 192.0.2.10", session_id="s1", valid_from="2026-01-15")
            new = store.add("deploy is 198.51.100.7", session_id="s2", valid_from="2026-06-01")
            store.supersede(old, new)
            assert store.unsupersede(old) is True
            assert store.session("s1")[0].valid_to is None
            assert store.session("s1")[0].superseded_by is None

    def test_reinforce_is_visible_through_the_session_view(self) -> None:
        # ``reinforce`` deliberately does not mark the index dirty -- no token
        # changed -- so nothing would ever repair the second map.
        with (
            tempfile.TemporaryDirectory() as tmp,
            MemoryStore(Path(tmp) / "brain.db") as store,
        ):
            mid = store.add("deploy target is 192.0.2.10", session_id="s1")
            assert store.session("s1")[0].weight == 0.5
            assert store.reinforce(mid) == pytest.approx(0.53)
            assert store.session("s1")[0].weight == pytest.approx(0.53)

    def test_decay_is_visible_through_the_session_view(self) -> None:
        with (
            tempfile.TemporaryDirectory() as tmp,
            MemoryStore(Path(tmp) / "brain.db") as store,
        ):
            store.add("deploy target is 192.0.2.10", session_id="s1")
            store.add("nginx rewrite rule lives here", session_id="s2")
            changed = store.decay(factor=0.5)
            assert changed == 2
            assert store.session("s1")[0].weight == pytest.approx(0.25)
            assert store.session("s2")[0].weight == pytest.approx(0.25)

    def test_a_by_id_read_sees_another_stores_write_when_it_is_not_the_owner(
        self,
    ) -> None:
        # ``_by_session_memory`` backs the CLI's "now ends at" line and the
        # ``add`` id echo. It reads ``_by_id``, so without its own refresh it
        # returns the snapshot from whichever read populated the cache -- a
        # long lived server would print a window that closed hours ago.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "brain.db"
            with MemoryStore(path) as a, MemoryStore(path) as b:
                mid = b.add("deploy target is 192.0.2.10", session_id="s1")
                a.session("s1")  # warm the cache without touching _by_id lookups
                b.supersede(mid, b.add("deploy is 198.51.100.7", session_id="s2"))
                seen = a._by_session_memory(mid)
                assert seen is not None
                assert seen.valid_to is not None

    def test_a_session_read_sees_another_stores_write(self) -> None:
        # Same file, second handle: the session view has to refresh, or a long
        # lived MCP server prints a snapshot from startup forever.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "brain.db"
            with MemoryStore(path) as a, MemoryStore(path) as b:
                mid = b.add("deploy target is 192.0.2.10", session_id="s1")
                a.session("s1")  # warm the cache
                b.supersede(
                    mid,
                    b.add("deploy is 198.51.100.7", session_id="s2"),
                )
                assert a.session("s1")[0].superseded_by is not None


class TestTheTransactionAxis:
    """What the store believed, which is not the same as what was true.

    ``valid_*`` answers "when was this true". ``known_*`` answers "when did
    this store hold that belief". A fact recorded today about last quarter has
    a valid window opening in January and a transaction window opening today.
    Asking the two axes the same date asks two different questions, and being
    able to tell the answers apart is the whole of what "bitemporal" means.
    """

    def test_a_new_memory_begins_to_be_known_when_it_was_written(self, store: MemoryStore) -> None:
        mid = store.add("deploy target is 192.0.2.10", session_id="s1")
        mem = store.memory(mid)
        assert mem is not None
        assert mem.known_from == mem.created_at
        assert mem.known_to is None

    def test_backdating_a_fact_does_not_backdate_the_belief(self, store: MemoryStore) -> None:
        """Recording what was true last quarter is not hearing it last quarter."""
        mid = store.add(
            "deploy target is 192.0.2.10",
            session_id="s1",
            valid_from="2026-01-15",
            timestamp="2026-08-10",
        )
        mem = store.memory(mid)
        assert mem is not None
        assert mem.valid_from == "2026-01-15T00:00:00+00:00"
        assert mem.known_from == "2026-08-10T00:00:00+00:00"

    def test_supersede_records_when_the_belief_was_replaced(self, store: MemoryStore) -> None:
        old = store.add(
            "deploy target is 192.0.2.10",
            session_id="s1",
            valid_from="2026-01-15",
            timestamp="2026-01-15",
        )
        new = store.add(
            "deploy is 198.51.100.7",
            session_id="s2",
            valid_from="2026-06-01",
            timestamp="2026-08-10",
        )
        assert store.supersede(old, new)
        old_mem = store.memory(old)
        assert old_mem is not None
        # The fact stopped being true in June; the belief ended in August, when
        # the correction finally arrived. Two events, two axes.
        assert old_mem.valid_to == "2026-06-01T00:00:00+00:00"
        assert old_mem.known_to == "2026-08-10T00:00:00+00:00"


class TestKnownAsOf:
    """``known_as_of`` answers "what did this store believe on that date".

    The timeline is the one the README uses: the deploy target was 192.0.2.10
    from January, it changed in June, and nobody wrote it down until August.
    """

    @pytest.fixture()
    def timeline(self, store: MemoryStore) -> MemoryStore:
        old = store.add(
            "deploy target is 192.0.2.10",
            session_id="s1",
            valid_from="2026-01-15",
            timestamp="2026-01-15",
        )
        new = store.add(
            "deploy is 198.51.100.7",
            session_id="s2",
            valid_from="2026-06-01",
            timestamp="2026-08-10",
        )
        assert store.supersede(old, new)
        return store

    def test_a_belief_stays_visible_after_its_validity_ended(self, timeline: MemoryStore) -> None:
        """July: the fact was already false, but nobody had told the store."""
        assert _results(timeline, "deploy", known_as_of="2026-07-01") == [
            "deploy target is 192.0.2.10"
        ]

    def test_a_correction_is_invisible_before_it_was_written(self, timeline: MemoryStore) -> None:
        assert "deploy is 198.51.100.7" not in _results(
            timeline, "deploy", known_as_of="2026-07-01"
        )

    def test_after_the_correction_the_belief_is_the_new_one(self, timeline: MemoryStore) -> None:
        assert _results(timeline, "deploy", known_as_of="2026-09-01") == ["deploy is 198.51.100.7"]

    def test_the_two_axes_answer_different_questions_on_the_same_date(
        self, timeline: MemoryStore
    ) -> None:
        """Same date, opposite answers. This is the only reason to have two."""
        believed = _results(timeline, "deploy", known_as_of="2026-07-01")
        happened = _results(timeline, "deploy", as_of="2026-07-01")
        assert believed == ["deploy target is 192.0.2.10"]
        assert happened == ["deploy is 198.51.100.7"]

    def test_both_axes_at_once_must_both_agree(self, timeline: MemoryStore) -> None:
        # Believed in July and true in March: the old fact answers both.
        assert _results(timeline, "deploy", as_of="2026-03-01", known_as_of="2026-07-01") == [
            "deploy target is 192.0.2.10"
        ]
        # Believed in September, woke up in March, and nothing satisfies both:
        # the old fact was not believed yet, the new one was not true yet.
        assert _results(timeline, "deploy", as_of="2026-03-01", known_as_of="2026-09-01") == []

    def test_a_question_before_anything_was_known_returns_nothing(
        self, timeline: MemoryStore
    ) -> None:
        assert _results(timeline, "deploy", known_as_of="2025-12-01") == []

    def test_the_transaction_window_is_half_open_at_the_end(self, timeline: MemoryStore) -> None:
        """The instant a correction lands belongs to the correction alone."""
        assert _results(timeline, "deploy", known_as_of="2026-08-10") == ["deploy is 198.51.100.7"]

    def test_the_default_read_ignores_the_transaction_axis(self, timeline: MemoryStore) -> None:
        assert _results(timeline, "deploy") == ["deploy is 198.51.100.7"]

    def test_unsupersede_reopens_the_transaction_window(self, timeline: MemoryStore) -> None:
        old = next(m.id for m in timeline.session("s1"))
        assert timeline.unsupersede(old)
        old_mem = timeline.memory(old)
        assert old_mem is not None
        assert old_mem.known_to is None
        # Believed again from the moment the link was withdrawn, so a September
        # question sees both facts rather than neither.
        assert "deploy target is 192.0.2.10" in _results(
            timeline, "deploy", known_as_of="2026-09-01"
        )

    def test_a_bad_instant_is_refused_not_ignored(self, timeline: MemoryStore) -> None:
        with pytest.raises(ValueError):
            timeline.search("deploy", known_as_of="last summer")


class TestExistingDatabasesOnTheTransactionAxis:
    """A store written before this feature knew it all along; nobody had asked."""

    def test_old_rows_are_believed_known_since_they_were_written(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "brain.db"
            db = sqlite3.connect(str(path))
            db.executescript(
                """
                CREATE TABLE memories (
                    id TEXT PRIMARY KEY, session_id TEXT NOT NULL, role TEXT NOT NULL,
                    content TEXT NOT NULL, created_at TEXT NOT NULL,
                    tokens TEXT NOT NULL DEFAULT '', kind TEXT NOT NULL DEFAULT 'raw',
                    importance REAL NOT NULL DEFAULT 0.5,
                    entities TEXT NOT NULL DEFAULT '', source_text TEXT,
                    tags TEXT NOT NULL DEFAULT '', superseded_by TEXT,
                    refs TEXT NOT NULL DEFAULT '',
                    fingerprint INTEGER NOT NULL DEFAULT 0,
                    accesses INTEGER NOT NULL DEFAULT 0,
                    weight REAL NOT NULL DEFAULT 0.5
                );
                """
            )
            db.execute(
                "INSERT INTO memories (id, session_id, role, content, created_at)"
                " VALUES ('oldrow', 's1', 'user', 'deploy target is 192.0.2.10',"
                " '2026-01-15T09:00:00+00:00')"
            )
            db.commit()
            db.close()

            with MemoryStore(path) as store:
                mem = store.memory("oldrow")
                assert mem is not None
                # The only evidence of when this was heard is when it was
                # written, so the transaction window opens there.
                assert mem.known_from == "2026-01-15T09:00:00+00:00"
                assert mem.known_to is None
                assert _results(store, "deploy", known_as_of="2026-02-01") == [
                    "deploy target is 192.0.2.10"
                ]
