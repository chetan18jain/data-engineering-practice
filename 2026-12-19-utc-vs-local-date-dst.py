"""Day 31 — Revenue per day: a UTC date is not a business date (DST).

Problem
-------
Events are stored with a UTC timestamp (correct — one unambiguous
instant). Finance asks for revenue per day in New York. The obvious
query buckets by the stored timestamp's date:

    SELECT to_date(event_ts) AS day, sum(amount) ... GROUP BY day

That is the UTC date, not the New York date. An order placed at
23:30 New York time on 8 March is 03:30 UTC on 9 March, so it lands
in the wrong day's revenue — every evening, all year, silently.
Daily totals still add up to the right grand total, so nothing
looks broken; the revenue is just attributed to the wrong days.

Concept
-------
Store instants in UTC, convert to the business timezone only when
bucketing:

    spark.conf.set("spark.sql.session.timeZone", "America/New_York")
    events.groupBy(F.to_date("event_ts").alias("local_day")) \\
          .agg(F.sum("amount").alias("revenue"))

Spark TIMESTAMP is an instant; to_date / date_trunc / hour render it
in the session timezone, so setting the session timezone is what
makes the bucket a local day. (from_utc_timestamp is for a naive
wall-clock value that merely *means* UTC — applying it to a true
instant double-shifts it.)

Two DST facts the conversion must survive, both in the sample data:

1. Spring forward (2026-03-08, 02:00 -> 03:00): the local day is
   23 hours long and 02:30 local never exists. A "day" is not
   24 hours, so day boundaries cannot be computed by adding
   86400 seconds to a midnight epoch.
2. Fall back (2026-11-01, 02:00 -> 01:00): the local day is
   25 hours and 01:30 local happens TWICE — once at UTC-4 (EDT),
   once at UTC-5 (EST), an hour apart. Stored as a naive local
   timestamp those two distinct events are indistinguishable:
   ordering, dedupe and "latest per key" all break. This is why
   the stored value must be the UTC instant and the local
   wall-clock only a derived, display/bucketing value.

Use an IANA zone name (America/New_York), never a fixed offset:
UTC-5 is only correct half the year.

Sample data (hand-checked)
--------------------------
UTC instant            New York local        amount
2026-03-07 04:30Z      2026-03-06 23:30 EST     10
2026-03-08 06:30Z      2026-03-08 01:30 EST     20
2026-03-08 07:30Z      2026-03-08 03:30 EDT     30  (02:30 skipped)
2026-03-09 03:30Z      2026-03-08 23:30 EDT     40
2026-11-01 05:30Z      2026-11-01 01:30 EDT     50
2026-11-01 06:30Z      2026-11-01 01:30 EST     60  (same wall clock!)
2026-11-02 04:30Z      2026-11-01 23:30 EST     70

Local-day revenue: 03-06: 10, 03-08: 90, 11-01: 180.
UTC-day revenue:   03-07: 10, 03-08: 50, 03-09: 40, 11-01: 110,
                   11-02: 70.  Same grand total (280), wrong days.

Run: python 2026-12-19-utc-vs-local-date-dst.py
     (the zoneinfo mirror runs anywhere; the PySpark form needs Spark)
"""
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

NEW_YORK = ZoneInfo("America/New_York")

# (UTC instant, amount) — the stored form.
EVENTS = [
    ("2026-03-07T04:30:00+00:00", 10),
    ("2026-03-08T06:30:00+00:00", 20),
    ("2026-03-08T07:30:00+00:00", 30),
    ("2026-03-09T03:30:00+00:00", 40),
    ("2026-11-01T05:30:00+00:00", 50),
    ("2026-11-01T06:30:00+00:00", 60),
    ("2026-11-02T04:30:00+00:00", 70),
]


def revenue_by_day(events, tz):
    """Bucket UTC instants by calendar date in timezone ``tz``."""
    totals = defaultdict(int)
    for instant, amount in events:
        local = datetime.fromisoformat(instant).astimezone(tz)
        totals[local.date().isoformat()] += amount
    return dict(sorted(totals.items()))


def local_day_length_hours(day: str, tz) -> float:
    """Hours between two local midnights — 23/24/25 around DST."""
    start = datetime.fromisoformat(day).replace(tzinfo=tz)
    end = (datetime.fromisoformat(day) + timedelta(days=1)).replace(
        tzinfo=tz)
    return (end.astimezone(timezone.utc)
            - start.astimezone(timezone.utc)).total_seconds() / 3600


def daily_revenue_spark(events):
    """The real PySpark form.

    ``event_ts`` is a TIMESTAMP (an instant, stored in UTC). Setting
    the session timezone makes to_date bucket by the New York
    calendar day; the stored instants are never rewritten.
    """
    from pyspark.sql import functions as F

    spark = events.sparkSession
    spark.conf.set("spark.sql.session.timeZone", "America/New_York")
    return (events
            .groupBy(F.to_date("event_ts").alias("local_day"))
            .agg(F.sum("amount").alias("revenue"))
            .orderBy("local_day"))


def main() -> None:
    local = revenue_by_day(EVENTS, NEW_YORK)
    utc = revenue_by_day(EVENTS, timezone.utc)

    assert local == {"2026-03-06": 10, "2026-03-08": 90,
                     "2026-11-01": 180}, local
    assert utc == {"2026-03-07": 10, "2026-03-08": 50,
                   "2026-03-09": 40, "2026-11-01": 110,
                   "2026-11-02": 70}, utc
    # Same grand total either way — which is why the bug ships.
    assert sum(local.values()) == sum(utc.values()) == 280

    # DST day lengths: a local day is not always 24 hours.
    assert local_day_length_hours("2026-03-08", NEW_YORK) == 23
    assert local_day_length_hours("2026-11-01", NEW_YORK) == 25
    assert local_day_length_hours("2026-03-09", NEW_YORK) == 24

    # Fall-back ambiguity: two instants an hour apart share one
    # naive local wall-clock reading; only the offset (or the UTC
    # instant) tells them apart.
    first = datetime.fromisoformat(EVENTS[4][0]).astimezone(NEW_YORK)
    second = datetime.fromisoformat(EVENTS[5][0]).astimezone(NEW_YORK)
    assert first.replace(tzinfo=None) == second.replace(tzinfo=None)
    assert first.utcoffset() != second.utcoffset()
    # Compare via UTC: subtracting two aware datetimes that share a
    # tzinfo object is wall-clock arithmetic in Python and would
    # report 0 here, hiding the repeated hour entirely.
    assert (second.astimezone(timezone.utc)
            - first.astimezone(timezone.utc)) == timedelta(hours=1)

    print("revenue by New York day:", local)
    print("revenue by UTC day:     ", utc)
    print("OK: bucket by local date; store the UTC instant.")


if __name__ == "__main__":
    main()
