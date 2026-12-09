"""Day 21 — Session windows with session_window().

Problem
-------
Click events arrive with a user id and a timestamp but no session id.
Sessions must be derived from a 30-minute inactivity gap, and each
session needs its event count and duration (last event minus first).

The manual way (Day 2: lag() for the gap, running sum() of a
session-start flag) works, but it is two window passes and the gap
logic is yours to get right. Spark has a native session window:
``F.session_window("event_time", "30 minutes")`` groups events into
sessions in a single aggregation — a new session starts whenever the
gap between consecutive events exceeds 30 minutes, and the window's
end is the last event's time plus the gap duration.

Concept
--------
``session_window`` is a *gap-based* window, not a fixed one: its
boundaries are decided by the data, not the clock. Inside
``groupBy("user_id", session_window(...))`` the window column is a
struct with ``start`` and ``end``; ``end`` is ``last event + gap``,
so the session's true duration is ``max(event_time) - min(event_time)``,
not ``end - start``. Because the window is data-driven, late events
belonging to an already-closed session are dropped once the watermark
passes — the same watermark rule as any other event-time window.

Sample data (hand-checked)
---------------------------
u1: 10:00, 10:10, 10:50, 11:00   gaps 10m, 40m, 10m
    -> session A [10:00, 10:10] (gap 40m breaks it), 2 events, 10 min
    -> session B [10:50, 11:00], 2 events, 10 min
u2: 10:05, 11:30                 gap 85m
    -> session A [10:05], 1 event, 0 min
    -> session B [11:30], 1 event, 0 min
Total: 4 sessions. Window end for u1 session A is 10:40
(10:10 + 30 min gap), not 10:10 — end is not the last event.

Run: python 2026-12-09-session-window-gap.py  (needs a Spark session)
"""
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StringType, StructField, StructType, TimestampType

GAP = "30 minutes"

EVENTS = [
    ("u1", "2026-12-09 10:00:00"),
    ("u1", "2026-12-09 10:10:00"),
    ("u1", "2026-12-09 10:50:00"),
    ("u1", "2026-12-09 11:00:00"),
    ("u2", "2026-12-09 10:05:00"),
    ("u2", "2026-12-09 11:30:00"),
]

SCHEMA = StructType([
    StructField("user_id", StringType()),
    StructField("event_time", TimestampType()),
])


def sessionize(spark, events):
    df = spark.createDataFrame(events, schema=SCHEMA)
    return (
        df.groupBy(
            "user_id",
            F.session_window("event_time", GAP).alias("session"),
        )
        .agg(
            F.count("*").alias("event_count"),
            F.min("event_time").alias("first_event"),
            F.max("event_time").alias("last_event"),
        )
        .withColumn(
            "duration_min",
            (F.unix_timestamp("last_event") - F.unix_timestamp("first_event")) / 60,
        )
        .select(
            "user_id",
            F.col("session.start").alias("session_start"),
            F.col("session.end").alias("session_end"),
            "event_count",
            "first_event",
            "last_event",
            "duration_min",
        )
        .orderBy("user_id", "session_start")
    )


def main():
    spark = SparkSession.builder.master("local[*]").appName("day21-session-window").getOrCreate()
    sessions = sessionize(spark, EVENTS)
    sessions.show(truncate=False)

    rows = sessions.collect()
    assert len(rows) == 4, f"expected 4 sessions, got {len(rows)}"

    u1 = [r for r in rows if r["user_id"] == "u1"]
    assert len(u1) == 2, "u1 must split into 2 sessions at the 40-minute gap"
    assert u1[0]["event_count"] == 2 and u1[0]["duration_min"] == 10
    assert u1[1]["event_count"] == 2 and u1[1]["duration_min"] == 10
    # Window end is last event + gap, not the last event itself.
    assert str(u1[0]["session_end"]) == "2026-12-09 10:40:00"

    u2 = [r for r in rows if r["user_id"] == "u2"]
    assert len(u2) == 2 and all(r["event_count"] == 1 for r in u2)
    assert all(r["duration_min"] == 0 for r in u2)

    print("OK: 4 sessions, gap split correct, window end = last event + gap")
    spark.stop()


if __name__ == "__main__":
    main()
