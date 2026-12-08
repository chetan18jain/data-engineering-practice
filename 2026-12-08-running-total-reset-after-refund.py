"""Day 20 — Running total that resets after a refund.

Problem: a customer ledger mixes purchases and refunds. The running
balance per customer must climb with each purchase — and drop back to
zero the moment a refund lands, so later purchases accumulate from
zero again. A plain cumulative sum never resets, and filtering the
refunds out first loses the reset points entirely.

Lesson: turn the reset events into segment boundaries. A cumulative
sum of a 0/1 refund flag over the customer's ordered events is
constant between refunds and jumps by 1 at each refund, so it labels
every row with its segment. Then a second cumulative sum of the amount
— with refund rows contributing 0 — partitioned by (customer,
segment) gives the balance that restarts after every refund.
"""

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, sum as _sum, when
from pyspark.sql.window import Window

spark = (SparkSession.builder
         .appName("day20-running-total-reset")
         .master("local[2]")
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

# --- Sample data (inline) -------------------------------------------------
# (customer, event order, type, amount). Refunds carry amount 0 here:
# the refund itself is the reset signal, not a negative amount.
events = spark.createDataFrame(
    [("C1", 1, "purchase", 100.0),
     ("C1", 2, "purchase", 50.0),
     ("C1", 3, "refund", 0.0),
     ("C1", 4, "purchase", 20.0),
     ("C1", 5, "purchase", 30.0),
     ("C2", 1, "purchase", 200.0),
     ("C2", 2, "refund", 0.0),
     ("C2", 3, "purchase", 10.0)],
    ["customer", "seq", "event_type", "amount"],
)

# --- The technique --------------------------------------------------------
# Window 1: segment id — cumulative count of refunds so far, including
# the current row, so the refund row itself opens the new segment.
ordered = Window.partitionBy("customer").orderBy("seq")
segmented = events.withColumn(
    "segment",
    _sum(when(col("event_type") == "refund", 1).otherwise(0))
    .over(ordered.rowsBetween(Window.unboundedPreceding,
                               Window.currentRow)))

# Window 2: running balance inside each (customer, segment); refund
# rows contribute 0, so the refund row's own balance is 0.
in_segment = (Window.partitionBy("customer", "segment")
              .orderBy("seq"))
result = segmented.withColumn(
    "balance",
    _sum(when(col("event_type") == "refund", 0.0).otherwise(col("amount")))
    .over(in_segment.rowsBetween(Window.unboundedPreceding,
                                 Window.currentRow)))

result.orderBy("customer", "seq").show(truncate=False)

# --- Check ----------------------------------------------------------------
got = [(r["customer"], r["seq"], r["balance"])
       for r in result.orderBy("customer", "seq").collect()]
expected = [("C1", 1, 100.0), ("C1", 2, 150.0), ("C1", 3, 0.0),
            ("C1", 4, 20.0), ("C1", 5, 50.0),
            ("C2", 1, 200.0), ("C2", 2, 0.0), ("C2", 3, 10.0)]
assert got == expected, f"{got} != {expected}"
print("OK: running balance resets to 0 at each refund and rebuilds after it.")
spark.stop()
