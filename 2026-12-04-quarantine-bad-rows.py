"""2026-12-04 — Quarantine bad rows: split a batch into valid and rejected frames in one pass.

Problem
-------
A raw orders batch mixes clean rows with defective ones — a NULL order id,
a negative amount, an unparseable date, an unknown channel. The usual fix
is a chain of ``filter()`` calls, one per rule, which re-scans the batch
for every rule and, worse, silently drops the bad rows: nobody can see
what was rejected or why, so the same broken source keeps shipping bad
data. Split the batch once into a valid frame and a rejected frame that
carries a reason per row.

Technique
----------
1. Compute one ``rejection_reason`` column with ``concat_ws("; ", ...)``
   over a ``when()`` per rule — a row failing two rules lists both.
   ``concat_ws`` skips NULLs, so a clean row gets an empty string.
2. Split with a single predicate: valid rows have an empty reason,
   rejected rows have a non-empty one. No rule is evaluated twice.
3. Assert the invariant ``valid + rejected == input`` — a split that
   loses rows is worse than no split at all.

Lesson
------
Never filter bad rows away — quarantine them. A rejection frame with a
reason column turns silent data loss into a visible, countable feed
(the error table your on-call dashboard reads), and building the
reasons in one ``concat_ws`` pass keeps the validation cost at a single
scan instead of one filter per rule. The same pattern drives the
bronze -> silver quarantine in a medallion pipeline.
"""

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, concat_ws, lit, to_date, when

spark = SparkSession.builder.master("local[1]").appName("quarantine-bad-rows").getOrCreate()

# --- Sample data: 8 orders, 4 clean, 4 defective (one fails two rules). -----
raw = [
    ("O-1001", "2026-12-01", "WEB", 250.00),    # clean
    ("O-1002", "2026-12-01", "APP", 99.50),     # clean
    ("O-1003", "2026-12-02", "STORE", 175.00),  # clean
    ("O-1004", "2026-12-02", "WEB", 40.00),     # clean
    (None, "2026-12-02", "WEB", 60.00),         # missing order id
    ("O-1006", "2026-12-03", "APP", -15.00),    # negative amount
    ("O-1007", "not-a-date", "WEB", 80.00),     # unparseable date
    ("O-1008", "2026-12-03", "KIOSK", None),    # unknown channel + NULL amount
]
orders = spark.createDataFrame(raw, ["order_id", "order_date", "channel", "amount"])

# --- 1. One rejection_reason column, one pass over the rules -----------------
VALID_CHANNELS = ["WEB", "APP", "STORE"]
checked = orders \
    .withColumn("parsed_date", to_date(col("order_date"), "yyyy-MM-dd")) \
    .withColumn("rejection_reason", concat_ws("; ",
        when(col("order_id").isNull(), lit("missing order_id")),
        when(col("amount").isNull() | (col("amount") <= 0), lit("amount must be > 0")),
        when(col("parsed_date").isNull(), lit("unparseable order_date")),
        when(~col("channel").isin(VALID_CHANNELS), lit("unknown channel")),
    ))

# --- 2. Split on the single reason column ------------------------------------
valid = checked.filter(col("rejection_reason") == "").drop("rejection_reason", "parsed_date")
rejected = checked.filter(col("rejection_reason") != "").drop("parsed_date")

valid.show(truncate=False)
# +--------+----------+-------+------+
# |order_id|order_date|channel|amount|
# +--------+----------+-------+------+
# |O-1001  |2026-12-01|WEB    |250.0 |
# |O-1002  |2026-12-01|APP    |99.5  |
# |O-1003  |2026-12-02|STORE  |175.0 |
# |O-1004  |2026-12-02|WEB    |40.0  |
# +--------+----------+-------+------+

rejected.select("order_id", "rejection_reason").show(truncate=False)
# +--------+--------------------------------------+
# |order_id|rejection_reason                      |
# +--------+--------------------------------------+
# |NULL    |missing order_id                      |
# |O-1006  |amount must be > 0                    |
# |O-1007  |unparseable order_date                |
# |O-1008  |amount must be > 0; unknown channel   |
# +--------+--------------------------------------+

# --- 3. Invariant: no row lost in the split ----------------------------------
assert valid.count() + rejected.count() == orders.count() == 8
assert valid.count() == 4 and rejected.count() == 4
assert rejected.filter(col("order_id") == "O-1008").first()["rejection_reason"] == \
    "amount must be > 0; unknown channel", "a row failing two rules must list both"
print("OK: 4 valid, 4 quarantined with reasons, 0 rows lost")

spark.stop()
