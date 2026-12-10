"""Day 22 — Cumulative distinct customers per day.

Problem
-------
A daily report needs, for each day, the number of *distinct*
customers who have ordered so far — the running total of unique
customers, not the daily count. Day 2 must count a customer who
already ordered on day 1 only once, and a customer who orders twice
in one day must count once.

The obvious tool, ``countDistinct``, is not a window function in
Spark — it cannot run over a window at all. The workaround is
``collect_set`` over an unbounded-preceding window: it accumulates
every distinct customer seen up to the current row, and ``size()``
of that set is the cumulative distinct count.

Concept
--------
First collapse to distinct (date, customer) pairs — a customer who
orders twice in a day contributes one pair, so the set never sees a
duplicate. Then a window ordered by date with
``rowsBetween(unboundedPreceding, currentRow)`` carries the running
set forward: the last row of each date holds the full set for that
date, so ``max(size(seen))`` grouped by date is the cumulative
distinct count for the day. ``collect_set`` ignores NULLs, so a NULL
customer id never inflates the count.

The same pass also gives new customers per day for free: the first
date each customer appears (``min(order_date)`` per customer) is
that customer's acquisition day, so counting customers by their
first-seen date is the daily-new column.

Scale warning: this keeps every distinct customer id in memory on a
single partition (the window has no PARTITION BY, so there is one
partition). Fine for a daily report over thousands of customers;
for millions, use ``approx_count_distinct`` (HyperLogLog sketch)
instead, or compute daily sets and union them incrementally.

Sample data (hand-checked)
---------------------------
2026-12-01: C1, C2            -> cumulative 2, new 2
2026-12-02: C2, C3            -> cumulative 3, new 1 (C3; C2 already seen)
2026-12-03: C1, C4, C4        -> cumulative 4, new 1 (C4; C1 seen, C4 twice)
2026-12-04: (no orders)      -> no row: a date with no orders has no
                               pair to carry the window, so it is
                               absent unless joined back to a date spine
                               (see Day 15 for the spine pattern).

Run: python 2026-12-10-cumulative-distinct-customers.py  (needs a Spark session)
"""
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import StringType, StructField, StructType

ORDERS = [
    ("2026-12-01", "C1"),
    ("2026-12-01", "C2"),
    ("2026-12-02", "C2"),
    ("2026-12-02", "C3"),
    ("2026-12-03", "C1"),
    ("2026-12-03", "C4"),
    ("2026-12-03", "C4"),  # same customer twice in one day: counts once
]

SCHEMA = StructType([
    StructField("order_date", StringType()),
    StructField("customer_id", StringType()),
])


def cumulative_distinct(spark, orders):
    pairs = (
        spark.createDataFrame(orders, schema=SCHEMA)
        .select("order_date", "customer_id")
        .distinct()
    )
    running = Window.orderBy("order_date").rowsBetween(
        Window.unboundedPreceding, Window.currentRow
    )
    seen = pairs.withColumn(
        "seen_so_far", F.collect_set("customer_id").over(running)
    )
    cumulative = (
        seen.groupBy("order_date")
        .agg(F.max(F.size("seen_so_far")).alias("cumulative_distinct_customers"))
    )
    first_seen = (
        pairs.groupBy("customer_id")
        .agg(F.min("order_date").alias("first_order_date"))
        .groupBy("first_order_date")
        .agg(F.count("*").alias("new_customers"))
    )
    return (
        cumulative.join(
            first_seen,
            cumulative["order_date"] == first_seen["first_order_date"],
            "left",
        )
        .select("order_date", "cumulative_distinct_customers", "new_customers")
        .orderBy("order_date")
    )


def main():
    spark = SparkSession.builder.master("local[*]").appName("day22-cumulative-distinct").getOrCreate()
    result = cumulative_distinct(spark, ORDERS)
    result.show(truncate=False)

    rows = {r["order_date"]: r for r in result.collect()}
    assert len(rows) == 3, f"expected 3 days, got {len(rows)}"

    assert rows["2026-12-01"]["cumulative_distinct_customers"] == 2
    assert rows["2026-12-01"]["new_customers"] == 2
    # C2 repeats from day 1: cumulative grows by 1 (C3), not 2.
    assert rows["2026-12-02"]["cumulative_distinct_customers"] == 3
    assert rows["2026-12-02"]["new_customers"] == 1
    # C1 repeats, C4 orders twice: cumulative grows by 1, new is 1.
    assert rows["2026-12-03"]["cumulative_distinct_customers"] == 4
    assert rows["2026-12-03"]["new_customers"] == 1

    print("OK: cumulative 2 / 3 / 4, new 2 / 1 / 1 — repeats never double-count")
    spark.stop()


if __name__ == "__main__":
    main()
