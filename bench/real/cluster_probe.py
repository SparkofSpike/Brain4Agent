"""Is there anything to aggregate across sessions in a real store?

"Cross-session aggregation" has been listed as not built since the first README,
and the honest reason is that nobody measured whether the thing it would
aggregate exists. AGENTS.md records one relevant fact -- the live store is 2898
single-turn sessions, so `session_fold` cannot help it -- but that says the store
has no multi-turn sessions, not that the same subject never recurs.

Two different mechanisms, because they answer two different questions:

1. **Near-duplicate pairs** (SimHash, threshold 10). If a working agent
   re-records the same decision in several sessions, those pairs exist and are
   cross-session. This is what `duplicates_of` reports one memory at a time, and
   what a consolidation pass would have to merge.

2. **Shared rare terms.** A memory about `BRAIN4AGENT_REINFORCE` and another
   about the same variable are on one subject without being near-duplicates.
   Bucketing by document frequency <= RARE_DF and reporting how many distinct
   sessions each term's bucket spans says whether "the same topic" is spread out
   or concentrated.

Read-only, via `snapshot()` (a plain file copy drops the WAL). Prints no memory
text -- only counts, term document frequencies and session spans -- because the
store it is pointed at holds real conversation.

    python -m bench.real.cluster_probe --db <copy of a store>
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from brain4agent.simhash import DEFAULT_THRESHOLD, fingerprint, hamming, shingles
from brain4agent.tokenize import both_tokens

# A term in 1..RARE_DF memories of a 3k store is specific enough to be a subject
# label; above it the term is vocabulary, not a topic.
RARE_DF = 6


def load(db: Path) -> tuple[list[tuple[str, str, str]], list[str]]:
    """(id, session_id, content) rows and id-ordered contents."""
    conn = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "SELECT id, session_id, content FROM memories ORDER BY rowid"
        ).fetchall()
    finally:
        conn.close()
    return rows, [r[2] for r in rows]


def duplicate_pairs(prints: list[int], sessions: list[str], threshold: int) -> dict[str, int]:
    pairs = 0
    cross = 0
    same_session = 0
    # Fingerprint 0 means empty text; near_duplicate refuses it, mirror that here.
    for i in range(len(prints)):
        if not prints[i]:
            continue
        for j in range(i + 1, len(prints)):
            if not prints[j]:
                continue
            if hamming(prints[i], prints[j]) <= threshold:
                pairs += 1
                if sessions[i] == sessions[j]:
                    same_session += 1
                else:
                    cross += 1
    return {"pairs": pairs, "cross_session": cross, "same_session": same_session}


def duplicate_quality(prints: list[int], contents: list[str], threshold: int) -> dict[str, object]:
    """How many of the SimHash matches are actually the same statement.

    SimHash hashes 3-character shingles, and this store's median memory is 80
    characters -- about 78 shingles, where a reworded sentence and an unrelated
    one land in the same neighbourhood. Measuring the pairs without checking
    them would report thousands of duplicates that a consolidation pass would
    then merge: two memories about different subjects, joined by a threshold
    tuned for paragraphs.

    Jaccard over the same shingle sets is the check, because it is exact. A pair
    counts as real at >= 0.5 overlap; below that the match is a collision.
    """
    exact = 0
    real = 0
    weak = 0
    for i in range(len(prints)):
        if not prints[i]:
            continue
        a = set(shingles(contents[i]))
        for j in range(i + 1, len(prints)):
            if not prints[j]:
                continue
            if hamming(prints[i], prints[j]) > threshold:
                continue
            b = set(shingles(contents[j]))
            union = len(a | b)
            jac = len(a & b) / union if union else 0.0
            if jac >= 1.0:
                exact += 1
            elif jac >= 0.5:
                real += 1
            else:
                weak += 1
    return {"exact_text": exact, "jaccard_ge_0.5": real, "collision": weak}


def exact_group_coverage(contents: list[str]) -> tuple[dict[str, object], list[bool]]:
    """How much of the store prints on normalised text, and what SimHash adds.

    The grouping the product actually ships keys on lowercased, whitespace-collapsed
    text. That is a design choice, so it needs a number behind it rather than an
    opinion about whether similarity would be nicer: measure both and report the
    difference.

    A row is *exact-covered* when its normalised key occurs more than once. A row is
    *near-covered* when some other row is within ``threshold`` Hamming bits and
    overlaps it at Jaccard >= 0.5 -- the same quality bar ``duplicate_quality``
    uses, so the two numbers are comparable. The interesting number is
    ``rows_only_near``: what a similarity pass would find that exact grouping misses.

    The flag list is returned alongside the counts so ``near_dup_extra_rows`` can
    reuse it instead of normalising every memory twice.
    """
    keys = [" ".join(c.lower().split()) for c in contents]
    counts = Counter(keys)
    exact = [bool(k) and counts[k] > 1 for k in keys]
    summary: dict[str, object] = {
        "exact_keys": sum(1 for k in counts if k and counts[k] > 1),
        "exact_rows": sum(exact),
    }
    return summary, exact


def near_dup_extra_rows(
    prints: list[int], contents: list[str], exact_rows: list[bool], threshold: int
) -> dict[str, int]:
    """Rows a similarity pass covers that exact grouping does not.

    Split out of ``exact_group_coverage`` because it needs the fingerprints and the
    exact result together; keeping them in one function would make the cheap
    measurement pay for the O(n^2) one.
    """
    near = list(exact_rows)
    for i in range(len(prints)):
        if not prints[i] or near[i]:
            continue
        a = set(shingles(contents[i]))
        for j in range(len(prints)):
            if i == j or not prints[j]:
                continue
            if hamming(prints[i], prints[j]) > threshold:
                continue
            b = set(shingles(contents[j]))
            union = len(a | b)
            if union and len(a & b) / union >= 0.5:
                near[i] = True
                break
    near_rows = sum(near)
    exact_only = sum(exact_rows)
    return {
        "near_rows": near_rows,
        "exact_rows": exact_only,
        "rows_only_near": near_rows - exact_only,
    }


def rare_term_buckets(rows: list[tuple[str, str, str]], rare_df: int) -> dict[str, object]:
    docs: list[set[str]] = []
    for _, _, content in rows:
        docs.append({t for t in both_tokens(content) if len(t) > 1})

    df = Counter()
    for terms in docs:
        df.update(terms)

    buckets: dict[str, set[str]] = defaultdict(set)  # term -> session ids
    hits: dict[str, int] = defaultdict(int)  # term -> memories
    for idx, terms in enumerate(docs):
        sid = rows[idx][1]
        for term in terms:
            if df[term] <= rare_df:
                buckets[term].add(sid)
                hits[term] += 1

    spans = [len(v) for v in buckets.values()]
    multi = [(t, len(s), hits[t]) for t, s in buckets.items() if len(s) > 1]
    multi.sort(key=lambda item: (-item[1], -item[2], item[0]))
    ordered = sorted(spans)
    return {
        "rare_terms": len(buckets),
        "span_median": statistics.median(ordered) if ordered else 0,
        "span_p90": ordered[int(len(ordered) * 0.9)] if ordered else 0,
        "span_max": ordered[-1] if ordered else 0,
        "terms_in_more_than_one_session": len(multi),
        # Only the widest buckets, term text included: a term is a search term,
        # not memory content, so it is safe to print.
        "widest": multi[:15],
    }


def _pct(part: int, whole: int) -> str:
    """One decimal place, and no crash on an empty store."""
    return f"{100.0 * part / whole:.1f}" if whole else "0.0"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, required=True, help="a copy of a real store")
    ap.add_argument("--threshold", type=int, default=DEFAULT_THRESHOLD)
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args(argv)

    if not args.db.exists():
        print(f"no such store: {args.db}", flush=True)
        return 2

    rows, contents = load(args.db)
    sessions = [r[1] for r in rows]
    prints = [fingerprint(c) for c in contents]
    per_session = Counter(sessions)

    dup = duplicate_pairs(prints, sessions, args.threshold)
    quality = duplicate_quality(prints, contents, args.threshold)
    grouping, exact_flags = exact_group_coverage(contents)
    extra = near_dup_extra_rows(prints, contents, exact_flags, args.threshold)
    rare = rare_term_buckets(rows, RARE_DF)

    report = {
        "source": args.db.name,
        "rows": len(rows),
        "sessions": len(per_session),
        "memories_per_session_median": statistics.median(sorted(per_session.values())),
        "memories_per_session_max": max(per_session.values()),
        "threshold": args.threshold,
        "duplicates": dup,
        "duplicate_quality": quality,
        "grouping": {**grouping, **extra},
        "duplicate_pairs_per_memory": round(dup["pairs"] / max(1, len(rows)), 3),
        "rare_df": RARE_DF,
        "rare": rare,
    }

    print(f"source                 {report['source']}")
    print(f"rows                   {report['rows']}")
    print(f"sessions               {report['sessions']}")
    print(
        f"memories per session   median {report['memories_per_session_median']}  "
        f"max {report['memories_per_session_max']}"
    )
    print(
        f"near duplicates        {dup['pairs']} pairs  "
        f"cross-session {dup['cross_session']}  same-session {dup['same_session']}"
    )
    print(
        f"  of those             exact text {quality['exact_text']}  "
        f"jaccard>=0.5 {quality['jaccard_ge_0.5']}  "
        f"collision {quality['collision']}"
    )
    print(f"rare terms (df<={RARE_DF})    {rare['rare_terms']}")
    print(
        f"  session span         median {rare['span_median']}  "
        f"p90 {rare['span_p90']}  max {rare['span_max']}"
    )
    print(f"  span > 1 session     {rare['terms_in_more_than_one_session']}")
    print(
        f"grouping               {grouping['exact_rows']} rows in {grouping['exact_keys']} "
        f"exact groups  ({_pct(grouping['exact_rows'], len(rows))}% of rows)"
    )
    print(
        f"  simhash adds         {extra['rows_only_near']} rows "
        f"(near {extra['near_rows']} vs exact {extra['exact_rows']})"
    )
    if rare["widest"]:
        print("  widest buckets:")
        for term, span, count in rare["widest"]:
            print(f"    {term:<28} {span} sessions  {count} memories")

    if args.json is not None:
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
