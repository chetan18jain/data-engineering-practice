"""2026-12-03 — Pivot monthly revenue by channel, filling missing months with 0.

Problem
-------
A fact table has one row per (month, channel, revenue). A plain ``pivot()``
only emits the (month, channel) pairs that exist, so months where a channel
had no sales vanish from the report instead of showing 0 — and a month with
no sales at all disappears entirely. Build a complete month x channel grid
with 0s in the gaps.

Technique
----------
1. Build a month spine with ``sequence()`` + ``explode()`` over the min/max
   month, so every month in range exists even with no sales.
2. Cross join the spine with the distinct channel list — the full grid.
3. Left join the facts onto the grid, ``coalesce(revenue, 0)``.
4. ``groupBy("month").pivot("channel").sum("revenue")`` — the pivot now sees
   every combination, so no month or channel goes missing.
5. ``fillna(0)`` on the pivoted columns as a belt-and-braces guard (a channel
   added after the spine was built would still surface as NULL).

Lesson
------
``pivot()`` reports only what the data contains — it never invents missing
combinations. When a report must show the full grid (every month, every
channel), build the grid first (spine x dimension) and left-join the facts
onto it; pivot last. The same spine pattern fixes sparse time-series
reports, cohort tables, and any matrix where a zero is meaningful.
"""

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    coalesce, col, explode, expr, lit,
    max as spark_max, min as spark_min,
    sum as spark_sum, to_date,
)

spark = SparkSession.builder.master("local[1]").appName("pivot-month-spine").getOrCreate()

# --- Sample data: (month, channel, revenue). WEB has no sales in Feb,
# APP has no sales in Jan, and Mar has no sales at all. ----------------------
raw = [
    ("2026-01-01", "WEB", 1200),
    ("2026-01-01", "APP", None),      # APP row exists but revenue is NULL
    ("2026-02-01", "APP", 900),
    ("2026-04-01", "WEB", 1500),
    ("2026-04-01", "APP", 700),
]
facts = spark.createDataFrame(raw, ["month", "channel", "revenue"]) \
    .withColumn("month", to_date(col("month")))

# --- 1. Month spine from min to max month in the facts -----------------------
bounds = facts.agg(spark_min("month").alias("lo"), spark_max("month").alias("hi")).first()
months = spark.createDataFrame([(bounds["lo"], bounds["hi"])], ["lo", "hi"]) \
    .select(explode(expr("sequence(lo, hi, interval 1 month)")).alias("month"))

# --- 2. Full grid: every month x every channel ------------------------------
channels = facts.select("channel").distinct()
grid = months.crossJoin(channels)

# --- 3. Left join facts; missing pairs become NULL, then 0 ------------------
joined = grid.join(facts, ["month", "channel"], "left") \
    .withColumn("revenue", coalesce(col("revenue"), lit(0)))

# --- 4. Pivot: one row per month, one column per channel --------------------
pivoted = joined.groupBy("month").pivot("channel").agg(spark_sum("revenue"))
pivoted = pivoted.fillna(0).orderBy("month")

pivoted.show()
# +----------+---+-----+
# |     month|APP|  WEB|
# +----------+---+-----+
# |2026-01-01|  0| 1200|
# |2026-02-01|900|    0|
# |2026-03-01|  0|    0|
# |2026-04-01|700| 1500|
# +----------+---+-----+

# --- 5. Sanity check: every month in range present, no NULLs ---------------
assert pivoted.count() == 4, "spine should give Jan..Apr"
assert pivoted.filter(col("APP").isNull() | col("WEB").isNull()).count() == 0
print("OK: full month x channel grid, gaps filled with 0")

spark.stop()
