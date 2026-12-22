"""Day 34 — Delta VACUUM deletes the files time travel needs.

Problem
-------
A Delta table is updated daily. On day 10 someone asks to reproduce
last Monday's report with time travel:

    spark.read.format("delta").option("versionAsOf", 2).load(path)

and it fails — even though the transaction log still lists version 2.
The nightly maintenance job ran ``VACUUM`` with a short retention, and
VACUUM physically deleted the data files that only old versions
referenced. The log remembers the version; the files are gone.

Lesson
------
Delta time travel is two things, not one:

* the transaction log (``_delta_log``) records which files each
  version consists of — this is never vacuumed away, and
  ``DESCRIBE HISTORY`` keeps showing every version;
* the Parquet data files themselves — VACUUM deletes files that are
  no longer referenced by the *current* version once they are older
  than the retention threshold (default 7 days /
  ``delta.deletedFileRetentionDuration``).

So the time-travel window is exactly the VACUUM retention window.
``VACUUM ... RETAIN 0 HOURS`` (a common "clean up storage" mistake)
destroys every historical version immediately while leaving history
looking intact. Delta even refuses a retention under 7 days unless
``spark.databricks.delta.retentionDurationCheck.enabled=false`` —
that guard exists precisely because of this failure mode.

Rule: set retention from the audit/reproducibility requirement
first ("we must reproduce any report from the last 30 days" ->
retain 30 days), then vacuum. Storage savings come second.

This file mirrors the mechanics in pure Python (no Spark needed):
versions reference file sets, VACUUM deletes unreferenced files
older than the retention, and time travel to a version succeeds
only if all of its files still exist. The PySpark equivalent is
shown at the bottom.
"""

# Each version: (day_written, set of data files it consists of).
# An UPDATE/MERGE writes new files and marks old ones removed;
# removed files stay on disk until VACUUM deletes them.
VERSIONS = {
    0: (0, {"f1.parquet", "f2.parquet"}),          # initial load, day 0
    1: (1, {"f1.parquet", "f3.parquet"}),          # f2 rewritten as f3
    2: (2, {"f4.parquet", "f3.parquet"}),          # f1 rewritten as f4
    3: (9, {"f4.parquet", "f5.parquet"}),          # f3 rewritten as f5
}
# Day each file stopped being referenced by the latest version
# (None = still referenced today, VACUUM must never touch it).
REMOVED_ON = {"f1.parquet": 2, "f2.parquet": 1, "f3.parquet": 9,
              "f4.parquet": None, "f5.parquet": None}


def vacuum(today: int, retain_days: int) -> set:
    """Files VACUUM deletes: unreferenced AND removed longer ago
    than the retention. Referenced files are untouchable at any age."""
    return {f for f, removed in REMOVED_ON.items()
            if removed is not None and today - removed > retain_days}


def time_travel(version: int, deleted: set) -> bool:
    """versionAsOf works only if every file of that version survives."""
    _, files = VERSIONS[version]
    return files.isdisjoint(deleted)


def main() -> None:
    today = 10

    # Default retention (7 days): f2 (removed day 1) and f1 (day 2)
    # are past it and deleted; f3 (removed day 9) survives.
    deleted = vacuum(today, retain_days=7)
    assert deleted == {"f1.parquet", "f2.parquet"}, deleted
    assert time_travel(3, deleted)          # current version: fine
    assert time_travel(2, deleted)          # f4+f3: both survive
    assert not time_travel(1, deleted)      # needs f1 -> gone
    assert not time_travel(0, deleted)      # needs f1 and f2 -> gone

    # Retention sized to a 30-day audit window: nothing is old
    # enough to delete, every version is still reproducible.
    deleted = vacuum(today, retain_days=30)
    assert deleted == set(), deleted
    assert all(time_travel(v, deleted) for v in VERSIONS)

    # The RETAIN 0 HOURS mistake: every unreferenced file goes,
    # including f3 removed yesterday — only the current version
    # survives, while DESCRIBE HISTORY still lists all four.
    deleted = vacuum(today, retain_days=0)
    assert deleted == {"f1.parquet", "f2.parquet", "f3.parquet"}, deleted
    assert time_travel(3, deleted)
    assert not any(time_travel(v, deleted) for v in (0, 1, 2))

    # A referenced file is never vacuumed, however old it is:
    # f4 has been in the table since day 2 and stays.
    assert "f4.parquet" not in vacuum(today=10_000, retain_days=0)

    print("All assertions passed: time-travel window == VACUUM retention.")

    # PySpark / Delta equivalent:
    #
    #   from delta.tables import DeltaTable
    #   table = DeltaTable.forPath(spark, "data/silver/orders")
    #   table.history().show()                 # log: all versions listed
    #   table.vacuum(retentionHours=24 * 30)   # keep 30 days of history
    #   spark.read.format("delta") \
    #        .option("versionAsOf", 2).load("data/silver/orders")
    #   # ...or .option("timestampAsOf", "2026-12-15") for a point in time


if __name__ == "__main__":
    main()
