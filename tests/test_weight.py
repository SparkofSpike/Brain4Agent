"""Tests for reinforcement, decay, weight-based pruning, and weight blending.

The design constraint these pin down: **nothing changes by default**. Every
published benchmark number was measured with `weight_blend=0`, and a corpus that
never calls `reinforce()` must score exactly as it did before weights existed.
The mechanism is opt-in because it has not been measured to help ranking; only
pruning has a reason to use it.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from brain4agent import MemoryStore


class TestReinforce:
    def test_starts_at_importance(self, tmp_path: Path) -> None:
        with MemoryStore(tmp_path / "r.db") as s:
            mid = s.add("主库是 MySQL", importance=0.4)
            assert s.memory(mid).weight == pytest.approx(0.4)  # type: ignore[union-attr]

    def test_increments(self, tmp_path: Path) -> None:
        with MemoryStore(tmp_path / "r.db") as s:
            mid = s.add("主库是 MySQL")
            assert s.reinforce(mid) == pytest.approx(0.53)
            assert s.reinforce(mid) == pytest.approx(0.56)

    def test_capped_at_one(self, tmp_path: Path) -> None:
        with MemoryStore(tmp_path / "r.db") as s:
            mid = s.add("主库是 MySQL", importance=0.99)
            for _ in range(10):
                s.reinforce(mid)
            assert s.memory(mid).weight == pytest.approx(1.0)  # type: ignore[union-attr]

    def test_unknown_id_returns_none(self, tmp_path: Path) -> None:
        with MemoryStore(tmp_path / "r.db") as s:
            assert s.reinforce("nope") is None

    def test_persists(self, tmp_path: Path) -> None:
        path = tmp_path / "r.db"
        with MemoryStore(path) as s:
            mid = s.add("主库是 MySQL")
            s.reinforce(mid)
        with MemoryStore(path) as s:
            assert s.memory(mid).weight == pytest.approx(0.53)  # type: ignore[union-attr]


class TestDecay:
    def test_multiplies(self, tmp_path: Path) -> None:
        with MemoryStore(tmp_path / "d.db") as s:
            mid = s.add("主库是 MySQL", importance=0.8)
            assert s.decay(factor=0.5) == 1
            assert s.memory(mid).weight == pytest.approx(0.4)  # type: ignore[union-attr]

    def test_floor_clamps(self, tmp_path: Path) -> None:
        with MemoryStore(tmp_path / "d.db") as s:
            mid = s.add("主库是 MySQL", importance=0.1)
            for _ in range(20):
                s.decay(factor=0.5, floor=0.05)
            assert s.memory(mid).weight == pytest.approx(0.05)  # type: ignore[union-attr]

    def test_invalid_factor_rejected(self, tmp_path: Path) -> None:
        with MemoryStore(tmp_path / "d.db") as s:
            with pytest.raises(ValueError, match="factor"):
                s.decay(factor=1.5)
            with pytest.raises(ValueError, match="factor"):
                s.decay(factor=0.0)

    def test_no_op_returns_zero(self, tmp_path: Path) -> None:
        with MemoryStore(tmp_path / "d.db") as s:
            assert s.decay(factor=1.0) == 0


class TestPruneByWeight:
    def test_dry_run_counts_without_deleting(self, tmp_path: Path) -> None:
        with MemoryStore(tmp_path / "p.db") as s:
            mid = s.add("主库是 MySQL", importance=0.1)
            assert s.prune_by_weight(floor=0.5, dry_run=True) == 1
            assert s.memory(mid) is not None

    def test_deletes_below_floor(self, tmp_path: Path) -> None:
        with MemoryStore(tmp_path / "p.db") as s:
            low = s.add("低权重", importance=0.1)
            high = s.add("高权重", importance=0.9)
            assert s.prune_by_weight(floor=0.5) == 1
            assert s.memory(low) is None
            assert s.memory(high) is not None

    def test_reinforced_memory_survives(self, tmp_path: Path) -> None:
        """The point of the whole exercise: use protects a memory from pruning."""
        with MemoryStore(tmp_path / "p.db") as s:
            mid = s.add("常用的那条", importance=0.1)
            for _ in range(5):
                s.reinforce(mid)  # 0.1 -> 0.25
            assert s.prune_by_weight(floor=0.2) == 0
            assert s.memory(mid) is not None

    def test_refuses_to_empty_the_store(self, tmp_path: Path) -> None:
        """The measured footgun, pinned.

        With uniform decay and no reinforcement, 45 passes drop every row at the
        default weight from 0.5 to 0.0497 -- below the 0.05 floor -- so the naive
        pair of calls deletes *the whole store* in one step, and 44 passes delete
        nothing. That cliff is what this guard exists to turn into an error.
        """
        with MemoryStore(tmp_path / "p.db") as s:
            for i in range(10):
                s.add(f"第 {i} 条", importance=0.5)
            for _ in range(45):
                s.decay(factor=0.95, protect_accessed=False)
            with pytest.raises(ValueError, match="refusing to delete"):
                s.prune_by_weight(floor=0.05)
            assert s.stats()["turns"] == 10  # still all there

    def test_dry_run_reports_the_bulk_case_without_raising(self, tmp_path: Path) -> None:
        """A dry run must be able to *warn* about a wipe, or it is useless."""
        with MemoryStore(tmp_path / "p.db") as s:
            for i in range(10):
                s.add(f"第 {i} 条", importance=0.5)
            for _ in range(45):
                s.decay(factor=0.95, protect_accessed=False)
            assert s.prune_by_weight(floor=0.05, dry_run=True) == 10
            assert s.stats()["turns"] == 10

    def test_max_fraction_one_is_the_override(self, tmp_path: Path) -> None:
        with MemoryStore(tmp_path / "p.db") as s:
            for i in range(10):
                s.add(f"第 {i} 条", importance=0.5)
            for _ in range(45):
                s.decay(factor=0.95, protect_accessed=False)
            assert s.prune_by_weight(floor=0.05, max_fraction=1.0) == 10


class TestDecayProtectsAccessed:
    def test_used_memory_does_not_decay(self, tmp_path: Path) -> None:
        """The real store's shape: every row at default weight, so decay alone
        has no signal to work with. Usage is the signal, and it has to survive."""
        with MemoryStore(tmp_path / "d.db") as s:
            used = s.add("主库是 MySQL", session_id="used")
            unused = s.add("完全无关的内容", session_id="unused")
            s.search("MySQL")
            for _ in range(50):
                s.decay(factor=0.95)
            assert s.memory(used).weight == pytest.approx(0.5)  # type: ignore[union-attr]
            assert s.memory(unused).weight < 0.05  # type: ignore[union-attr]
            # And the guard leaves the used one alone: 1 of 2 is under the half.
            assert s.prune_by_weight(floor=0.05) == 1
            assert s.memory(used) is not None

    def test_no_protect_restores_uniform_decay(self, tmp_path: Path) -> None:
        with MemoryStore(tmp_path / "d.db") as s:
            mid = s.add("主库是 MySQL")
            s.search("MySQL")
            s.decay(factor=0.5, protect_accessed=False)
            assert s.memory(mid).weight == pytest.approx(0.25)  # type: ignore[union-attr]


class TestReinforceOnSearch:
    def test_off_by_default(self, tmp_path: Path) -> None:
        """Every published benchmark number was measured with this off."""
        with MemoryStore(tmp_path / "s.db") as s:
            mid = s.add("主库是 MySQL")
            s.search("MySQL")
            assert s.memory(mid).weight == pytest.approx(0.5)  # type: ignore[union-attr]

    def test_on_search_raises_weight(self, tmp_path: Path) -> None:
        with MemoryStore(tmp_path / "s.db") as s:
            s.reinforce_on_search = True
            mid = s.add("主库是 MySQL")
            s.search("MySQL")
            assert s.memory(mid).weight == pytest.approx(0.53)  # type: ignore[union-attr]


class TestWeightBlend:
    def test_zero_is_a_no_op(self, tmp_path: Path) -> None:
        with MemoryStore(tmp_path / "b.db") as s:
            s.add("主库是 MySQL 8.0", session_id="a")
            b = s.add("主库是 MySQL 8.0", session_id="b")
            for _ in range(5):
                s.reinforce(b)
            default = [e.session_id for e in s.search("主库 MySQL", top_k=2).evidence]
            explicit = [
                e.session_id for e in s.search("主库 MySQL", top_k=2, weight_blend=0.0).evidence
            ]
            assert default == explicit

    def test_blend_reorders_by_weight(self, tmp_path: Path) -> None:
        with MemoryStore(tmp_path / "b.db") as s:
            s.add("主库是 MySQL 8.0", session_id="a")
            b = s.add("主库是 MySQL 8.0", session_id="b")
            for _ in range(5):
                s.reinforce(b)
            blended = [
                e.session_id for e in s.search("主库 MySQL", top_k=2, weight_blend=1.0).evidence
            ]
            assert blended[0] == "b"

    def test_neutral_weight_keeps_score(self, tmp_path: Path) -> None:
        """A memory at the default 0.5 is unaffected even at full blend."""
        with MemoryStore(tmp_path / "b.db") as s:
            s.add("主库是 MySQL 8.0")
            plain = s.search("主库", top_k=1).evidence[0].score
            blended = s.search("主库", top_k=1, weight_blend=1.0).evidence[0].score
            assert plain == pytest.approx(blended)
