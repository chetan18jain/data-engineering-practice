"""Day 23 — Latest status per order with ``max(struct(...))``.

Problem
-------
An order-events feed has one row per status change, arriving out of
order. The report needs one row per order: its *current* status,
i.e. the status on the row with the greatest ``event_ts``.

The usual answers all cost more than they look. ``max(event_ts)``
alone gives the timestamp but not the status that came with it.
Joining back on ``(order_id, max_ts)`` breaks when two events share
that timestamp — both join, and the order appears twice. A
``row_number()`` window works (Day 1) but sorts every event within
its order just to keep one row.

Concept
-------
Spark compares structs field by field, left to right — the same
lexicographic rule as tuple comparison in Python. So packing the
ordering keys *first* and the payload *last* turns "the row with
the greatest timestamp" into a plain aggregate:

    max(struct(event_ts, seq, status)).status

``max`` keeps the struct with the greatest ``event_ts``; ties on
``event_ts`` fall through to ``seq`` (the feed's per-order sequence
number), so the winner is deterministic instead of whichever row
the join happened to match. ``.status`` then pulls the payload out
of the winning struct. One ``groupBy`` aggregation, no window sort,
no self-join, exactly one row per order by construction.

Field order is the whole trick: ``struct(status, event_ts)`` would
maximise the status string alphabetically and return nonsense.
And a NULL ``event_ts`` must be filtered first — a struct whose
first field is NULL does not compare the way intuition suggests,
so undated events are excluded rather than silently winning or
losing.

Sample data (hand-checked)
--------------------------
O1: placed 09:00, shipped 11:00, delivered 15:00 -> delivered
O2: shipped 10:00 seq 2, placed 10:00 seq 1 (same ts,
    arrived reversed)                            -> shipped (seq wins)
O3: cancelled 08:30, placed 08:00                -> cancelled
O4: placed 09:15, plus a NULL-ts "refunded" row  -> placed
    (undated row excluded, not treated as newest)

Run: python 2026-12-11-latest-status-struct-max.py  (needs a Spark session)
"""
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import LongType, StringType, StructField, StructType

EVENTS = [
    ("O1", "2026-12-11 09:00:00", 1, "placed"),
    ("O1", "2026-12-11 15:00:00", 3, "delivered"),
    ("O1", "2026-12-11 11:00:00", 2, "shipped"),
    ("O2", "2026-12-11 10:00:00", 2, "shipped"),   # same ts as seq 1
    ("O2", "2026-12-11 10:00:00", 1, "placed"),
    ("O3", "2026-12-11 08:30:00", 2, "cancelled"),
    ("O3", "2026-12-11 08:00:00", 1, "placed"),
    ("O4", "2026-12-11 09:15:00", 1, "placed"),
    ("O4", None, 2, "refunded"),                    # undated: excluded
]

SCHEMA = StructType([
    StructField("order_id", StringType()),
    StructField("event_ts", StringType()),
    StructField("seq", LongType()),
    StructField("status", StringType()),
])


def latest_status(spark, events):
    df = (
        spark.createDataFrame(events, schema=SCHEMA)
        .withColumn("event_ts", F.to_timestamp("event_ts"))
        .filter(F.col("event_ts").isNotNull())
    )
    return (
        df.groupBy("order_id")
        .agg(
            # Ordering keys first, payload last: max() over the struct
            # is "greatest event_ts, then greatest seq", and .status
            # is the payload that travelled with the winning row.
            F.max(F.struct("event_ts", "seq", "status"))
            .getField("status")
            .alias("current_status")
        )
        .orderBy("order_id")
    )


def main():
    spark = SparkSession.builder.master("local[*]").appName(
        "day23-latest-status-struct-max").getOrCreate()
    result = latest_status(spark, EVENTS)
    result.show(truncate=False)

    rows = {r["order_id"]: r["current_status"] for r in result.collect()}
    assert len(rows) == 4, f"expected one row per order, got {len(rows)}"
    assert rows["O1"] == "delivered"
    # Same timestamp: seq 2 beats seq 1, whichever arrived first.
    assert rows["O2"] == "shipped"
    assert rows["O3"] == "cancelled"
    # The NULL-ts refund is excluded, not treated as the newest event.
    assert rows["O4"] == "placed"

    print("OK: delivered / shipped (seq tie-break) / cancelled / placed")
    spark.stop()


if __name__ == "__main__":
    main()
