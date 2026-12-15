"""Day 27 — Hash-based change detection: compare rows without comparing every column.

Problem
-------
An incremental load receives a full snapshot of a dimension every day
and must write only the rows that actually changed. Comparing every
tracked column between snapshot and target means a long chain of
NULL-safe comparisons (``NOT eqNullSafe(a, b) OR ...``) that has to
be edited every time a column is added — and one forgotten column
means changes to it are silently never loaded.

Concept
-------
Hash the tracked columns into ONE value per row, store that hash on
the target, and change detection collapses to a single comparison:

    row_hash = md5(concat_ws('|', coalesce(cast(col as string), '<NULL>')
                             for col in tracked_columns))

Two details decide whether this is correct or quietly wrong:

1. NULLs must not vanish. ``concat_ws`` SKIPS null arguments, so
   ``('a', NULL, 'b')`` and ``('a', 'b', NULL)`` hash identically —
   a value moving between columns looks like "no change". Coalesce
   every column to a sentinel that cannot occur in real data first,
   so each column always contributes exactly one field.
2. Field boundaries must be unambiguous. Without a separator,
   ``('ab', 'c')`` and ``('a', 'bc')`` collide. A separator that
   cannot appear inside a value (or escaping) keeps the encoding
   injective; hashing is only as sound as the string you feed it.

Cast before hashing so the hash is over values, not types: the
integer 10 and the string '10' from a re-typed source column should
not register as a change on every row. (The flip side: if a type
change SHOULD count as a change, hash the raw representation
deliberately — decide, do not drift into it.)

The hash then drives the load: join snapshot to target on the key,
keep rows where the key is new OR the hashes differ. Unchanged rows
never reach the MERGE, so Delta writes (and downstream change feeds)
only carry real changes. The pure-Python version below mirrors the
Spark expression exactly and runs anywhere; ``add_row_hash`` is the
PySpark form used in a real job.

Sample data (hand-checked)
--------------------------
Target:   1|Asha|Hyderabad   2|Ravi|Pune   3|Meera|<NULL>
Snapshot: 1|Asha|Hyderabad   (unchanged)
          2|Ravi|Mumbai      (city changed)
          3|Meera|Goa        (NULL -> value: a change, caught only
                              because the sentinel made NULL a field)
          4|Kiran|Delhi      (new key)
Changed/new keys: {2, 3, 4}. Key 1 hashes identically on both sides.
Collision guards: ('a', None, 'b') != ('a', 'b', None) and
('ab', 'c') != ('a', 'bc').

Run: python 2026-12-15-hash-change-detection.py
     (the Python mirror runs anywhere; add_row_hash needs PySpark)
"""
import hashlib

NULL_SENTINEL = "<NULL>"
SEPARATOR = "|"


def row_hash(values) -> str:
    """Hash one row's tracked values, NULL- and boundary-safe."""
    fields = [NULL_SENTINEL if v is None else str(v) for v in values]
    return hashlib.md5(SEPARATOR.join(fields).encode()).hexdigest()


def changed_keys(target: dict, snapshot: dict) -> set:
    """Keys that are new in the snapshot or whose tracked values changed.

    Both arguments map key -> tuple of tracked-column values. In the
    real job the target side stores the hash computed at load time,
    so this comparison is hash-vs-hash, never a column-by-column diff.
    """
    return {
        key
        for key, values in snapshot.items()
        if key not in target or row_hash(values) != row_hash(target[key])
    }


def add_row_hash(df, tracked_columns):
    """PySpark form: add a ``row_hash`` column over the tracked columns."""
    from pyspark.sql import functions as F

    fields = [
        F.coalesce(F.col(c).cast("string"), F.lit(NULL_SENTINEL))
        for c in tracked_columns
    ]
    return df.withColumn(
        "row_hash", F.md5(F.concat_ws(SEPARATOR, *fields))
    )


def main():
    target = {
        1: ("Asha", "Hyderabad"),
        2: ("Ravi", "Pune"),
        3: ("Meera", None),
    }
    snapshot = {
        1: ("Asha", "Hyderabad"),
        2: ("Ravi", "Mumbai"),
        3: ("Meera", "Goa"),
        4: ("Kiran", "Delhi"),
    }
    assert changed_keys(target, snapshot) == {2, 3, 4}
    assert row_hash(target[1]) == row_hash(snapshot[1])
    # The two collisions the sentinel + separator exist to prevent.
    assert row_hash(("a", None, "b")) != row_hash(("a", "b", None))
    assert row_hash(("ab", "c")) != row_hash(("a", "bc"))
    # A NULL-to-NULL row is unchanged, not a perpetual "change".
    assert changed_keys({3: ("Meera", None)}, {3: ("Meera", None)}) == set()
    print("changed/new keys:", sorted(changed_keys(target, snapshot)))
    print("All assertions passed.")


if __name__ == "__main__":
    main()
