"""Day 28 — Delta MERGE with a stale-update guard: last writer is not
always the newest data.

Problem
-------
An upsert feed arrives out of order: a retry replays yesterday's
batch after today's has already landed. A plain Delta MERGE

    whenMatchedUpdateAll() / whenNotMatchedInsertAll()

applies whatever arrives LAST, so the replayed stale row overwrites
the newer one and the table silently goes backwards in time. The
merge succeeded, the counts look right, and the data is wrong.

Concept
-------
Put the freshness rule INSIDE the matched clause:

    target.merge(source, "target.id = source.id") \\
        .whenMatchedUpdateAll(
            condition="source.updated_at > target.updated_at") \\
        .whenNotMatchedInsertAll() \\
        .execute()

A matched row whose source version is older (or equal — a replay of
the same version) simply does not fire the update clause, and with
no other matched clause it is left untouched. New keys still insert.
Three details matter:

1. The guard compares SOURCE time to TARGET time, not to "now".
   A row that is old in absolute terms still wins if the target is
   older; a fresh-looking replay still loses to a newer target.
2. Strictly greater, not >=. An equal timestamp is the same version
   arriving again (or a tie you cannot order) — re-applying it is a
   wasted write at best, and with >= a same-timestamp conflicting
   payload flip-flops the row on every replay.
3. The guard does not dedupe the SOURCE. If one batch carries two
   versions of a key, MERGE fails with "multiple source rows matched
   the same target row" — dedupe the batch to the latest version per
   key first (Day 1), then merge. Guard and dedupe solve different
   halves: within-batch order vs across-batch order.

The pure-Python mirror below implements exactly those semantics and
runs anywhere; ``merge_guarded`` is the Delta form used in a real job.

Sample data (hand-checked)
--------------------------
Target:  1|Asha|Hyderabad|2026-12-15   2|Ravi|Pune|2026-12-10
Source:  1|Asha|Bangalore|2026-12-14   (stale replay -> rejected)
         2|Ravi|Mumbai|2026-12-16      (newer -> updates)
         3|Meera|Goa|2026-12-16        (new key -> inserts)
         2|Ravi|Pune|2026-12-10        (same version replay, but the
                                        batch must be deduped first —
                                        shown in the mirror as a
                                        second, separate merge)
Result:  1 stays Hyderabad/12-15, 2 becomes Mumbai/12-16,
         3 inserted. Replaying the whole source again changes
         nothing (idempotent).

Run: python 2026-12-16-delta-merge-stale-update-guard.py
     (the Python mirror runs anywhere; merge_guarded needs
      PySpark + delta-spark)
"""


def merge_mirror(target: dict, source_rows: list) -> dict:
    """Guarded upsert over {id: (name, city, updated_at)}.

    Mirrors whenMatchedUpdateAll(condition="source.updated_at >
    target.updated_at") + whenNotMatchedInsertAll(). Dates are ISO
    strings, so lexicographic comparison is chronological.
    """
    result = dict(target)
    for row_id, name, city, updated_at in source_rows:
        current = result.get(row_id)
        if current is None or updated_at > current[2]:
            result[row_id] = (name, city, updated_at)
        # else: matched but stale/equal — no clause fires, row kept.
    return result


def merge_guarded(spark, target_path: str, source_df) -> None:
    """The real Delta MERGE. Source must already be deduped to one
    row per id (latest version), or MERGE raises on multiple matches.
    """
    from delta.tables import DeltaTable

    target = DeltaTable.forPath(spark, target_path)
    (target.alias("target")
        .merge(source_df.alias("source"), "target.id = source.id")
        .whenMatchedUpdateAll(
            condition="source.updated_at > target.updated_at")
        .whenNotMatchedInsertAll()
        .execute())


def main() -> None:
    target = {
        1: ("Asha", "Hyderabad", "2026-12-15"),
        2: ("Ravi", "Pune", "2026-12-10"),
    }
    source = [
        (1, "Asha", "Bangalore", "2026-12-14"),  # stale: rejected
        (2, "Ravi", "Mumbai", "2026-12-16"),     # newer: updates
        (3, "Meera", "Goa", "2026-12-16"),       # new: inserts
    ]
    merged = merge_mirror(target, source)
    assert merged[1] == ("Asha", "Hyderabad", "2026-12-15"), merged
    assert merged[2] == ("Ravi", "Mumbai", "2026-12-16"), merged
    assert merged[3] == ("Meera", "Goa", "2026-12-16"), merged

    # Idempotent replay: applying the same batch again is a no-op,
    # because every source row is now stale or equal to the target.
    assert merge_mirror(merged, source) == merged

    # Equal timestamp does not overwrite (strictly-greater guard).
    tie = merge_mirror(merged, [(2, "Ravi", "Chennai", "2026-12-16")])
    assert tie[2] == ("Ravi", "Mumbai", "2026-12-16"), tie

    for row_id in sorted(merged):
        print(row_id, *merged[row_id], sep="|")
    print("OK: stale replay rejected, newer row won, replay idempotent.")


if __name__ == "__main__":
    main()
