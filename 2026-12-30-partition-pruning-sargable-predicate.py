"""Day 39 — Partition pruning needs a sargable predicate.

Problem
-------
Orders are partitioned by `order_date` (one folder per day), yet the
December revenue query reads every file in the table:

    SELECT sum(amount) FROM orders
    WHERE year(order_date) = 2026 AND month(order_date) = 12

Nothing is wrong with the result — it reconciles — but the scan is
the whole table, every day, and it gets slower as history grows.

Lesson
------
Partition pruning compares the predicate against partition VALUES
before opening any file. It can only do that when the partition
column appears bare on one side of a comparison against a constant
— a "sargable" predicate (Search ARGument ABLE):

    WHERE order_date >= DATE '2026-12-01'
      AND order_date <  DATE '2027-01-01'

Wrap the column in a function — year(order_date), cast(order_date
as string), date_trunc('month', order_date) — and the engine would
have to evaluate the function for every partition value to decide;
most engines simply give up pruning and scan everything (some
rewrite a few known functions, never rely on it). The half-open
range also handles month lengths and leap years for free, where
`BETWEEN '2026-12-01' AND '2026-12-31'` silently drops a
timestamped row at 2026-12-31 14:00.

The same rule bites outside partitioning: a predicate on a derived
expression cannot use an index / data-skipping stats on the raw
column either. Keep the column bare, move the arithmetic onto the
constant side.

This file mirrors the pruning decision in pure Python: partitions
are date folders, and each predicate form is checked for whether
pruning can skip files before reading them. The PySpark form is
shown at the bottom. Runnable as-is; no Spark needed.
"""

from datetime import date, timedelta

# One partition (folder) per day for a year, ~50 MB each.
PARTITIONS = [date(2026, 1, 1) + timedelta(days=i) for i in range(365)]


def prune_with_range(start: date, end_exclusive: date) -> list[date]:
    """Sargable: bare column vs constants -> compare partition values."""
    return [p for p in PARTITIONS if start <= p < end_exclusive]


def prune_with_function(year: int, month: int) -> list[date]:
    """year(order_date)=.. AND month(order_date)=.. — the engine
    cannot prune on the wrapped column, so every partition is
    opened and the function evaluated per row. Modelled here as
    'scan all, filter after'."""
    scanned = list(PARTITIONS)  # nothing pruned
    kept = [p for p in scanned if p.year == year and p.month == month]
    return kept  # same answer, whole-table scan


def main() -> None:
    december = prune_with_range(date(2026, 12, 1), date(2027, 1, 1))
    assert len(december) == 31
    assert december[0] == date(2026, 12, 1)
    assert december[-1] == date(2026, 12, 31)

    # Same result from the function form — correctness was never
    # the problem; the scan is 365 partitions instead of 31.
    assert prune_with_function(2026, 12) == december
    scanned_range = len(december)
    scanned_function = len(PARTITIONS)
    assert scanned_function == 365 and scanned_range == 31

    # Half-open range vs BETWEEN on timestamps: a row at
    # 2026-12-31 14:00 is inside [Dec 1, Jan 1) but outside
    # BETWEEN DATE '2026-12-01' AND DATE '2026-12-31' (midnight).
    from datetime import datetime

    row_ts = datetime(2026, 12, 31, 14, 0)
    assert datetime(2026, 12, 1) <= row_ts < datetime(2027, 1, 1)
    assert not (datetime(2026, 12, 1) <= row_ts <= datetime(2026, 12, 31))

    # February in a leap year: the range form needs no day-count
    # arithmetic — next month's first day is the bound.
    feb_2028 = [date(2028, 2, 1) + timedelta(days=i) for i in range(29)]
    assert feb_2028[-1] == date(2028, 2, 29)

    print(f"range predicate:    scans {scanned_range} partitions")
    print(f"function predicate: scans {scanned_function} partitions")
    print("same December answer; only the scan differs")


# PySpark equivalent:
#
#   # Prunes to December's partitions only:
#   orders.filter(
#       (F.col("order_date") >= "2026-12-01")
#       & (F.col("order_date") < "2027-01-01"))
#
#   # Scans everything — order_date is wrapped in functions:
#   orders.filter(
#       (F.year("order_date") == 2026) & (F.month("order_date") == 12))
#
# Verify with df.explain(): look for PartitionFilters in the scan
# node; if the predicate shows only under Filter, nothing pruned.

if __name__ == "__main__":
    main()
