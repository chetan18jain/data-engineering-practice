"""2026-12-05 — Forward-fill missing sensor readings with last_value(ignoreNulls=True).

Problem
-------
Sensor readings arrive with gaps: a sensor reports a temperature, then
goes silent for a few ticks (NULL), then reports again. Downstream
aggregations and alerts need a value at every tick, so each NULL must
be filled with the sensor's most recent non-NULL reading — a forward
fill, per sensor, in timestamp order. The naive fix is a self-join to
the previous non-NULL row per sensor, which is O(n^2) in the worst
case and painful to write; a plain ``lag()`` only reaches one row back,
so two NULLs in a row defeat it.

Technique
----------
1. ``last_value(reading, ignorenulls=True)`` over a window partitioned
   by ``sensor_id``, ordered by ``ts``, with frame
   ``rowsBetween(Window.unboundedPreceding, Window.currentRow)``.
   The frame holds every reading up to and including the current row,
   and ``ignorenulls=True`` makes the function skip the NULLs inside
   it, so it returns the latest real reading seen so far.
2. ``ignorenulls=True`` is the whole trick: without it ``last_value``
   returns the current row's value, which is NULL exactly when you
   need a fill. ``first_value`` with the same flag fills backwards;
   the two together bracket a gap from both sides.
3. Leading NULLs — before a sensor's first real reading — stay NULL:
   there is nothing to fill from yet. Assert that separately instead
   of letting a ``coalesce(..., 0)`` invent a temperature that was
   never measured.

Lesson
------
A window function with an explicit frame replaces a self-join for any
"most recent value so far" problem: partition by the entity, order by
time, frame from the start to the current row, and let
``ignorenulls=True`` do the skipping. The same shape forward-fills
exchange rates, stock prices, and slowly changing attributes — and
whenever a fill invents data, keep the invented rows distinguishable
(a ``was_filled`` flag) so a later audit can tell measured from
carried-forward values.
"""

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, last_value, when
from pyspark.sql.window import Window

spark = SparkSession.builder.master("local[1]").appName("forward-fill-sensor-readings").getOrCreate()

# --- Sample data: 2 sensors, 6 ticks each; NULLs are silent ticks. -------
readings = [
    ("S1", "2026-12-05 09:00", 21.5),
    ("S1", "2026-12-05 09:01", None),   # fill -> 21.5
    ("S1", "2026-12-05 09:02", None),   # fill -> 21.5 (lag() alone fails here)
    ("S1", "2026-12-05 09:03", 22.0),
    ("S1", "2026-12-05 09:04", None),   # fill -> 22.0
    ("S1", "2026-12-05 09:05", 22.4),
    ("S2", "2026-12-05 09:00", None),   # leading NULL: stays NULL, nothing to fill from
    ("S2", "2026-12-05 09:01", 18.0),
    ("S2", "2026-12-05 09:02", None),   # fill -> 18.0
    ("S2", "2026-12-05 09:03", None),   # fill -> 18.0
    ("S2", "2026-12-05 09:04", 19.1),
    ("S2", "2026-12-05 09:05", None),   # fill -> 19.1
]

df = spark.createDataFrame(readings, ["sensor_id", "ts", "temperature"])

w = (
    Window.partitionBy("sensor_id")
    .orderBy("ts")
    .rowsBetween(Window.unboundedPreceding, Window.currentRow)
)

filled = df.withColumn(
    "temperature_filled",
    last_value(col("temperature"), ignorenulls=True).over(w),
).withColumn(
    "was_filled",
    col("temperature").isNull() & col("temperature_filled").isNotNull(),
)

filled.orderBy("sensor_id", "ts").show(truncate=False)

# --- Checks: every gap filled except leading NULLs; fills carry the last real value.
assert filled.filter(col("temperature_filled").isNull()).count() == 1  # only S2 09:00
assert filled.filter(col("was_filled")).count() == 6
assert (
    filled.filter((col("sensor_id") == "S1") & (col("ts") == "2026-12-05 09:02"))
    .select("temperature_filled")
    .first()[0]
    == 21.5
)
print("OK: 6 gaps forward-filled; 1 leading NULL correctly left unfilled.")

spark.stop()
