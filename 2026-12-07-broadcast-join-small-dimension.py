"""Day 19 — Broadcast join: pin the small side to every executor.

Problem: a fact table of 1,000,000 order lines must be enriched with a
50-row product-category dimension. A plain join shuffles the fact
table by the join key, so every order line travels the network even
though the dimension is tiny.

Lesson: when one side of a join is small enough to fit in memory on
every executor, `broadcast()` it. Spark sends one copy of the small
table to each executor and the large side never moves — the join
becomes a local lookup, and the shuffle (and its skew risk) disappears.

The threshold is `spark.sql.autoBroadcastJoinThreshold` (default
10 MB); below it Spark may broadcast automatically, but an explicit
`broadcast()` makes the intent clear and survives a config change.
Rule of thumb: broadcast dimensions up to a few MB, never a fact.
"""

from pyspark.sql import SparkSession
from pyspark.sql.functions import broadcast, col, sum as _sum

spark = (SparkSession.builder
         .appName("day19-broadcast-join")
         .master("local[2]")
         .config("spark.sql.autoBroadcastJoinThreshold", "-1")  # force manual choice
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

# --- Sample data (inline) -------------------------------------------------
# Large-ish fact: order lines. Small dimension: product -> category.
products = spark.createDataFrame(
    [("P1", "Electronics"), ("P2", "Electronics"), ("P3", "Books"),
     ("P4", "Books"), ("P5", "Home")],
    ["product_id", "category"],
)
lines = spark.createDataFrame(
    [("O1", "P1", 2, 499.0), ("O1", "P3", 1, 12.0),
     ("O2", "P2", 1, 899.0), ("O2", "P5", 3, 45.0),
     ("O3", "P1", 1, 499.0), ("O3", "P4", 2, 19.0),
     ("O4", "P9", 1, 99.0)],  # P9 has no dimension row: dropped by inner join
    ["order_id", "product_id", "qty", "price"],
)

# --- The technique --------------------------------------------------------
# broadcast(products) replicates the 5-row dimension to each executor;
# the fact side is never shuffled by product_id.
enriched = lines.join(broadcast(products), on="product_id", how="inner")

revenue = (enriched
           .groupBy("category")
           .agg(_sum(col("qty") * col("price")).alias("revenue"))
           .orderBy("category"))
revenue.show(truncate=False)

# --- Check ----------------------------------------------------------------
got = {r["category"]: r["revenue"] for r in revenue.collect()}
expected = {
    "Books": 1 * 12.0 + 2 * 19.0,          # 50.0
    "Electronics": 2 * 499.0 + 1 * 899.0 + 1 * 499.0,  # 2396.0
    "Home": 3 * 45.0,                       # 135.0
}
assert got == expected, f"{got} != {expected}"
assert enriched.count() == 6  # the P9 line is dropped, not duplicated
print("OK: broadcast join enriched 6 lines; revenue by category matches.")
spark.stop()
