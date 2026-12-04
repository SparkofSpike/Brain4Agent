"""What reinforcement would do to a real store, measured rather than assumed.

D-029 shipped `reinforce`/`decay`/`prune_by_weight` and measured nothing about
their value; D-030 ran that experiment on the imported nmem corpus and found
weight-based pruning keeps every memory that was ever retrieved. This probe asks
the same question of the store an agent actually uses.

The first version of this probe reported one number for the whole store and was
wrong for a reason worth keeping: of 2999 rows, 2893 carry `session_id` beginning
`fib:` and are the imported nmem corpus (`bench/nmem/import_to_b4a.py`), while
only 106 are sessions this store wrote itself. Access counts on the imported
rows are not usage: `bench.real.probe` runs leave-one-out queries over the whole
store and `MemoryStore.search` credits every hit (`store.py:1364`), so each run
adds to whatever it happened to retrieve. Their sum is 22069 and the max is 723;
22069 / 300 is 73.56, so no whole number of 300-query runs produces it. The count
therefore came from multiple invocations, possibly at different `--limit` values,
not from a person asking 22069 questions. Reporting both groups separately is the
honest version; a combined figure would have credited benchmark traffic to real use.

The 106 live rows are a different picture and also not clean: they are the agent's
own work notes, summed 261 accesses, max 11, and 23 never retrieved. Whether their
counts came from real recall or from this repository's own leave-one-out runs
against the live store cannot be separated after the fact -- nothing records which
caller bumped the counter. So the live group is reported with that caveat rather
than held up as ground truth.

Two things are reported, and neither is a retrieval score:

1. The weight distribution reinforcement would produce, under a stated mapping
   from access count to weight. The mapping is an assumption, not a measurement;
   it is printed so the assumption is visible.
2. How many memories `prune_by_weight` would delete at a given floor, and how
   much of that deleted text is irreplaceable.

Point 2 deliberately avoids the trap that makes the naive version meaningless.
Selecting a query from a memory's own words and then up-weighting that memory
because that query retrieved it is a closed loop: the query carries the answer,
retrieval rewards it, pruning keeps it, and the number says nothing about
whether anyone found the memory useful. Which is exactly why the imported rows
cannot be judged on their access count -- the loop already ran on them, 300 queries
at a time, and the 22069 total is that loop's own footprint.

Run on a copy. This probe never calls `search`, so even a copy is precaution.

    python -m bench.real.weight_probe --db <copy of a store>

It also reports what `decay` plus a default-floor prune would do, because the
library defaults (`decay(factor=0.95)`, `prune_by_weight(floor=0.05)`) and the
floors above disagree about what a single retrieval is worth. That section is
pure arithmetic on the weights read from the store; it was cross-checked against
`MemoryStore` itself (150 rows at 0.5 plus 150 reinforced once, decayed 0/5/44/
45/46/50 times, dry-run prune at floor 0.05), which produced identical counts.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

# `reinforce` caps weight at 1.0, starts at 0.5, and steps by 0.03 by default.
# So "retrieved once" is one step above neutral. Nothing in the store records
# *when* a retrieval happened, so decay cannot be modelled here; this reports
# the post-reinforcement state only.
DELTA = 0.03
NEUTRAL = 0.5
CAP = 1.0

# Sessions written by `bench/nmem/import_to_b4a.py` use this prefix (see that
# script's `session_id=f"fib:{f['id']}"`). Treated as a group because their
# access counts carry benchmark noise, not usage.
IMPORTED_PREFIX = "fib:"


def reinforced_weight(accesses: int) -> float:
    """The weight `accesses` would produce if every retrieval called reinforce.

    A convenience mapping, not a policy: it assumes one reinforce() per counted
    retrieval, which the product does not do today. Printed in the report so a
    reader can argue with the assumption instead of with a hidden number.
    """
    return min(CAP, NEUTRAL + DELTA * accesses)


# The library's shipped defaults, read from `MemoryStore.decay` and
# `MemoryStore.prune_by_weight` signatures.
DECAY_FACTOR = 0.95
PRUNE_FLOOR = 0.05


def decay_window() -> list[dict[str, object]]:
    """How many decay passes at defaults leave a never- vs once-retrieved row.

    `decay` is multiplicative, so this is `NEUTRAL * factor**n` for a row that
    never called `reinforce` and `reinforced_weight(1) * factor**n` for one that
    did. The floor test is `< floor`, matching `prune_by_weight`. Nothing here
    consults the store: it is arithmetic on the two starting weights, which is
    the whole point -- the window where the method does what it claims is a
    property of the constants, not of the data.
    """
    never0 = NEUTRAL
    once0 = reinforced_weight(1)
    out: list[dict[str, object]] = []
    for n in range(0, 70):
        nw = never0 * DECAY_FACTOR**n
        ow = once0 * DECAY_FACTOR**n
        out.append(
            {
                "decay_runs": n,
                "never_retrieved_weight": round(nw, 4),
                "once_retrieved_weight": round(ow, 4),
                "never_deleted": nw < PRUNE_FLOOR,
                "once_deleted": ow < PRUNE_FLOOR,
            }
        )
    return out


def decay_summary(window: list[dict[str, object]]) -> dict[str, object]:
    """The three boundaries, which is all a reader needs from the full table."""
    first_never = next((w["decay_runs"] for w in window if w["never_deleted"]), None)
    first_once = next((w["decay_runs"] for w in window if w["once_deleted"]), None)
    correct = [int(w["decay_runs"]) for w in window if w["never_deleted"] and not w["once_deleted"]]
    return {
        "never_retrieved_first_deleted_at_decay_run": first_never,
        "once_retrieved_first_deleted_at_decay_run": first_once,
        "decay_runs_where_the_distinction_holds": correct,
        "note": (
            "the only runs where weight-based pruning deletes what was never used "
            "and keeps what was used are bounded by these integers; the method is "
            "not usable outside them without changing factor or floor"
        ),
    }


Row = tuple[str, str, int, float, str]


def load_rows(db: Path) -> list[Row]:
    conn = sqlite3.connect(db)
    try:
        raw = conn.execute(
            "SELECT id, session_id, accesses, weight, content FROM memories ORDER BY rowid"
        ).fetchall()
    finally:
        conn.close()
    out: list[Row] = []
    for mid, sid, accesses, weight, content in raw:
        w = NEUTRAL if weight is None else float(weight)
        out.append((str(mid), str(sid or ""), int(accesses or 0), w, content or ""))
    return out


def distribution(values: list[float]) -> dict[str, object]:
    if not values:
        return {"n": 0}
    values = sorted(values)
    n = len(values)

    def at(q: float) -> float:
        return values[min(n - 1, int(q * (n - 1)))]

    return {
        "n": n,
        "min": round(values[0], 3),
        "p50": round(at(0.50), 3),
        "p90": round(at(0.90), 3),
        "p99": round(at(0.99), 3),
        "max": round(values[-1], 3),
        "at_neutral": sum(1 for v in values if v == NEUTRAL),
        "above_neutral": sum(1 for v in values if v > NEUTRAL),
    }


def group_report(rows: list[Row], floors: list[float]) -> dict[str, object]:
    """Everything the probe says about one group of memories."""
    accesses_by_id = {mid: acc for mid, _, acc, _, _ in rows}
    projected = {mid: reinforced_weight(acc) for mid, acc in accesses_by_id.items()}
    stored_weights = [w for _, _, _, w, _ in rows]

    total_chars = sum(len(text.strip()) for _, _, _, _, text in rows)
    text_counts: dict[str, int] = {}
    for _, _, _, _, text in rows:
        t = text.strip()
        if t:
            text_counts[t] = text_counts.get(t, 0) + 1

    ever_retrieved = sum(1 for acc in accesses_by_id.values() if acc > 0)

    out: dict[str, object] = {
        "rows": len(rows),
        "accesses": {
            "non_zero": ever_retrieved,
            "one": sum(1 for acc in accesses_by_id.values() if acc == 1),
            "max": max(accesses_by_id.values()) if accesses_by_id else 0,
        },
        "stored_weight": distribution(stored_weights),
        "projected_weight": distribution(list(projected.values())),
        "prune_by_weight": {},
    }

    for floor in floors:
        victims = [mid for mid, w in projected.items() if w < floor]
        victim_set = set(victims)
        kept_ever = sum(
            1 for mid, acc in accesses_by_id.items() if mid not in victim_set and acc > 0
        )
        lost_chars = sum(len(t.strip()) for mid, _, _, _, t in rows if mid in victim_set)
        lost_duplicated = sum(
            1
            for mid, _, _, _, t in rows
            if mid in victim_set and t.strip() and text_counts[t.strip()] > 1
        )
        out["prune_by_weight"][str(floor)] = {
            "deleted": len(victims),
            "kept": len(rows) - len(victims),
            "kept_pct": round((len(rows) - len(victims)) / len(rows) * 100, 1) if rows else 0.0,
            "deleted_ever_retrieved": sum(1 for m in victims if accesses_by_id[m] > 0),
            "kept_pct_of_ever_retrieved": (
                round(kept_ever / ever_retrieved * 100, 1) if ever_retrieved else 0.0
            ),
            "deleted_text_pct": (round(lost_chars / total_chars * 100, 1) if total_chars else 0.0),
            "deleted_with_duplicate_text": lost_duplicated,
        }
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Weight/pruning on a real store.")
    ap.add_argument("--db", required=True, type=Path)
    ap.add_argument(
        "--floors",
        default="0.3,0.5,0.55,0.6,0.65",
        help="comma-separated floors to report prune_by_weight at",
    )
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)

    if not args.db.exists():
        print(f"no such store: {args.db}", file=sys.stderr)
        return 2

    floors = [float(x) for x in args.floors.split(",") if x.strip()]
    rows = load_rows(args.db)
    if not rows:
        print("empty store", file=sys.stderr)
        return 2

    imported = [r for r in rows if r[1].startswith(IMPORTED_PREFIX)]
    live = [r for r in rows if not r[1].startswith(IMPORTED_PREFIX)]

    report: dict[str, object] = {
        "assumption": (
            f"weight = min({CAP}, {NEUTRAL} + {DELTA} * accesses), "
            "one reinforce per counted retrieval"
        ),
        "rows": len(rows),
        "groups": {
            "imported": group_report(imported, floors),
            "live": group_report(live, floors),
        },
        "note": (
            "fib access counts are benchmark traffic, not usage: bench.real.probe "
            "queries the store and search() credits every hit (store.py:1364); "
            "the 22069 total is not a whole multiple of a 300-query run, so it is "
            "multiple invocations rather than one. live counts are the agent's own "
            "notes, unseparable from probe runs against the live store."
        ),
        "decay_to_default_prune_floor": decay_summary(decay_window()),
    }

    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.json_out:
        args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"written to {args.json_out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
