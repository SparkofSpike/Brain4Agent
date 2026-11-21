"""Behaviour of supersession at the boundaries that a happy-path test misses.

Every test here pins a case that produces a *silently wrong* answer rather than
an error: a memory that disappears from its own scope, a score credited to a
row that did not match, or a correction that cannot be undone.

Written before the fixes, so each one was observed failing first.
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


class TestCrossScopeSupersession:
    """A correction must stay reachable from the scope the old memory was in.

    D-027 says replacing a memory must not make a fact unfindable. A tag filter
    is the second way that can happen: the memory is present, but the row that
    carries the scope label is no longer the row the search returns.
    """

    def test_old_scope_still_finds_the_correction(self, store: MemoryStore) -> None:
        old = store.add("deploy target is 192.0.2.10", session_id="old", tags=["scope:infra"])
        new = store.add("deploy moved to 198.51.100.7", session_id="new", tags=["scope:frontend"])
        store.supersede(old, new)
        result = store.search("deploy", tags=["scope:infra"])
        assert result.evidence, "the old scope lost the correction entirely"
        assert result.evidence[0].session_id == "new"

    def test_new_scope_still_finds_the_correction(self, store: MemoryStore) -> None:
        old = store.add("deploy target is 192.0.2.10", session_id="old", tags=["scope:infra"])
        new = store.add("deploy moved to 198.51.100.7", session_id="new", tags=["scope:frontend"])
        store.supersede(old, new)
        result = store.search("deploy", tags=["scope:frontend"])
        assert result.evidence and result.evidence[0].session_id == "new"

    def test_unrelated_scope_still_excludes_it(self, store: MemoryStore) -> None:
        """Inheriting the old scope must not make every scope a match."""
        old = store.add("deploy target is 192.0.2.10", session_id="old", tags=["scope:infra"])
        new = store.add("deploy moved to 198.51.100.7", session_id="new", tags=["scope:frontend"])
        store.supersede(old, new)
        assert store.search("deploy", tags=["scope:billing"]).evidence == []

    def test_untagged_old_memory_does_not_widen_scope(self, store: MemoryStore) -> None:
        """An untagged memory has no scope; the correction keeps only its own.

        The existing rule is that an untagged memory cannot be excluded by a
        scope filter. Inheriting "no tags" would be inheriting nothing, so the
        correction must still respect the filter it actually carries.
        """
        old = store.add("deploy target is 192.0.2.10", session_id="old")
        new = store.add("deploy moved to 198.51.100.7", session_id="new", tags=["scope:frontend"])
        store.supersede(old, new)
        assert store.search("deploy", tags=["scope:billing"]).evidence == []


class TestCorrectedScopeIsVisible:
    """The row a caller gets back must name the scope they can act on."""

    def test_evidence_row_reports_the_inherited_scope(self, store: MemoryStore) -> None:
        old = store.add("deploy target is 192.0.2.10", session_id="old", tags=["scope:infra"])
        new = store.add("deploy moved to 198.51.100.7", session_id="new", tags=["scope:frontend"])
        store.supersede(old, new)
        result = store.search("deploy", tags=["scope:infra"])
        assert result.evidence
        tags = set(result.evidence[0].memory.tags)
        assert "scope:infra" in tags, "the row a scope-filtered query returns lacks that scope"


class TestScoreAttribution:
    """The score came from the memory that matched, not the one returned.

    D-027 keeps the old score because the old memory is what matched. That is
    defensible, but the row gave no way to tell: ``matched_memory_id`` names the
    row the result was *redirected to*, which is also what ``memory.id`` says in
    the common case. A caller reading ``score 7.49`` beside ``coverage 0.00``
    cannot reconstruct why without the row the number came from.
    """

    def test_row_names_the_memory_whose_score_it_carries(self, store: MemoryStore) -> None:
        old = store.add("kubernetes ingress kubernetes ingress controller config")
        new = store.add("switched the deployment tool")
        store.supersede(old, new)
        result = store.search("kubernetes ingress controller")
        assert result.evidence
        row = result.evidence[0]
        # The redirect landed here...
        assert row.matched_memory_id == new
        # ...but the score was computed against this row, which is the old one.
        assert row.score_source == old, "the row cannot say which memory its score belongs to"

    def test_score_source_is_empty_when_nothing_was_redirected(self, store: MemoryStore) -> None:
        """An unredirected hit needs no explanation, so it carries none."""
        store.add("kubernetes ingress controller config")
        result = store.search("kubernetes ingress controller")
        assert result.evidence
        assert result.evidence[0].score_source == ""
