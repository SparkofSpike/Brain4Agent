"""``link()`` must not pay a full index rebuild for a column the index ignores.

``refs`` is not a ranking signal: ``_with_refs`` only decides *which rows
follow a hit*, and ``search`` filters those by tag, kind and window. So a link
never moves a score and never needs a rebuild.

It used to set ``_dirty = True`` anyway, and ``link()`` opens with
``_ensure_fresh()`` -- so every call in a run rebuilt the whole index on
entry. Measured on 20 / 50 / 120 memories: 19 / 49 / 119 rebuilds for
19 / 49 / 119 links, i.e. one per call, linear in corpus size and quadratic
over a run. With the patch: 0, 0, 0.

That is also why this is a *cost* bug and not a stale-data bug. Every read
path calls ``_ensure_fresh()``, so ``expand_refs`` was always correct -- it
paid a rebuild to become correct. The comment here once claimed otherwise and
was wrong; the rebuild count is the claim that survives.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from pathlib import Path

import pytest

from brain4agent import MemoryStore


@pytest.fixture()
def store():
    with tempfile.TemporaryDirectory() as tmp, MemoryStore(Path(tmp) / "brain.db") as s:
        yield s


def _count_reloads(store: MemoryStore) -> tuple[Callable[[], int], Callable[[], None]]:
    state = {"n": 0}
    original = type(store)._reload

    def counting(self):  # type: ignore[no-untyped-def]
        state["n"] += 1
        return original(self)

    type(store)._reload = counting

    def read() -> int:
        return state["n"]

    def uninstall() -> None:
        type(store)._reload = original

    return read, uninstall


class TestLinkDoesNotRebuild:
    def test_a_run_of_links_rebuilds_at_most_once(self, store: MemoryStore) -> None:
        """The read has to sit inside the counted window.

        Counting the loop alone proves nothing: ``link`` enters through
        ``_ensure_fresh``, which turns the flag into a rebuild at the *start*
        of the next call, so a run of N links costs N-1 rebuilds and a
        standalone loop would look clean. The trailing search is what makes
        the last flag observable.
        """
        ids = [
            store.add(f"note {i} about the deploy target", session_id=f"s{i}") for i in range(50)
        ]
        store._ensure_fresh()

        read, uninstall = _count_reloads(store)
        try:
            for i in range(49):
                store.link(ids[i], [ids[i + 1]])
            store.search("deploy target", top_k=1, expand_refs=True)
            rebuilds = read()
        finally:
            uninstall()

        assert rebuilds == 0, (
            f"49 links plus one read caused {rebuilds} full index rebuilds; "
            "link is dirtying an index that does not hold refs"
        )

    def test_the_expansion_still_sees_the_link_without_a_rebuild(self, store: MemoryStore) -> None:
        """Cheapness must not be bought with a stale in-memory row.

        ``_with_refs`` reads ``_by_id``, which the patch is what keeps current.
        """
        redis = store.add("Redis 用于会话存储", session_id="s1")
        rel = store.add("auth 服务依赖 Redis", session_id="s2")
        assert store.link(rel, [redis]) == 1

        result = store.search("auth 服务依赖", top_k=1, expand_refs=True)
        contents = [e.memory.content for e in result.evidence]
        assert len(contents) == 2, f"expansion lost the linked memory: {contents}"
        assert "Redis 用于会话存储" in contents

    def test_a_second_link_extends_the_same_row(self, store: MemoryStore) -> None:
        """``current + fresh`` must start from the patched value, not the DB."""
        a = store.add("a 相关内容")
        b = store.add("b 相关内容")
        c = store.add("c 相关内容")
        assert store.link(a, [b]) == 1
        assert store.link(a, [c]) == 1

        result = store.search("a 相关内容", top_k=1, expand_refs=True)
        assert len(result.evidence) == 3, "the second link replaced the first instead of adding"

    def test_the_patch_does_not_split_the_two_views(self, store: MemoryStore) -> None:
        """D-048's failure, applied to ``refs``: both maps must hold one object."""
        a = store.add("a 相关内容", session_id="s1")
        b = store.add("b 相关内容", session_id="s2")
        store.link(a, [b])

        by_id = store._by_id[a]
        by_session = [m for m in store._by_session["s1"] if m.id == a][0]
        assert by_id is by_session, "_patch left the session view holding the old object"
        assert by_id.refs == (b,)
