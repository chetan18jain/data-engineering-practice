"""Day 24 — Order totals from an items array, without exploding it.

Problem
-------
Each order row carries an ``items`` array of structs (sku, qty,
price, in_stock). The report needs, per order: the total value of
the in-stock items, how many in-stock items there are, and whether
anything on the order is out of stock.

Day 23's answer was ``explode_outer`` — one row per item, aggregate
back. That works, but it multiplies the row count, shuffles on the
group-by, and needs care not to lose orders whose array is empty.
When the question is *per order* and the array already lives on the
order row, exploding just to re-aggregate is a round trip.

Concept
-------
Higher-order functions apply a lambda to each element of an array
column, in place, one output row per input row:

    filter(items, x -> x.in_stock)              keep in-stock items
    transform(items, x -> x.qty * x.price)      line total per item
    aggregate(totals, 0D, (acc, x) -> acc + x) fold totals to a sum
    exists(items, x -> NOT x.in_stock)          any out of stock?

Chained, they answer the whole report with no explode, no join and
no group-by — the row count never changes, so an order with an
empty array simply folds to the aggregate's starting value (0)
instead of vanishing or needing ``explode_outer`` protection.

Two details matter. ``aggregate`` needs its starting value typed
(``0D`` for double): with a plain ``0`` Spark infers an integer
accumulator and the fold fails or truncates. And "total is 0" is
ambiguous — an empty order and an all-out-of-stock order both fold
to 0 — which is why ``exists`` rides along: it separates "nothing
ordered" from "nothing available", two states a bare total hides.

Sample data (hand-checked)
--------------------------
O1: A 2x100 in, B 1x50 out, C 3x10 in -> total 230, count 2, oos True
O2: D 1x999 in                        -> total 999, count 1, oos False
O3: (empty array)                     -> total 0,   count 0, oos False
O4: E 2x20 out                        -> total 0,   count 0, oos True

Run: python 2026-12-12-array-higher-order-functions.py  (needs a Spark session)
"""
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (ArrayType, BooleanType, DoubleType,
                               LongType, StringType, StructField,
                               StructType)

ITEM = StructType([
    StructField("sku", StringType()),
    StructField("qty", LongType()),
    StructField("price", DoubleType()),
    StructField("in_stock", BooleanType()),
])

SCHEMA = StructType([
    StructField("order_id", StringType()),
    StructField("items", ArrayType(ITEM)),
])

ORDERS = [
    ("O1", [("A", 2, 100.0, True), ("B", 1, 50.0, False),
            ("C", 3, 10.0, True)]),
    ("O2", [("D", 1, 999.0, True)]),
    ("O3", []),                                # empty: folds to 0
    ("O4", [("E", 2, 20.0, False)]),           # all out of stock
]


def order_totals(spark, orders):
    df = spark.createDataFrame(orders, schema=SCHEMA)
    in_stock = F.expr("filter(items, x -> x.in_stock)")
    return (
        df.withColumn("in_stock_items", in_stock)
        .select(
            "order_id",
            # transform each kept item to its line total, then fold
            # the array of totals into one sum. 0D: typed start value,
            # and the answer for an empty / all-out-of-stock order.
            F.expr(
                "aggregate(transform(in_stock_items, "
                "x -> x.qty * x.price), 0D, (acc, x) -> acc + x)"
            ).alias("order_total"),
            F.size("in_stock_items").alias("in_stock_count"),
            # Separates O3 (nothing ordered) from O4 (nothing
            # available) — both have order_total 0.
            F.expr("exists(items, x -> NOT x.in_stock)")
            .alias("has_out_of_stock"),
        )
        .orderBy("order_id")
    )


def main():
    spark = SparkSession.builder.master("local[*]").appName(
        "day24-array-higher-order-functions").getOrCreate()
    result = order_totals(spark, ORDERS)
    result.show(truncate=False)

    rows = {r["order_id"]: r for r in result.collect()}
    assert len(rows) == 4, f"one row per order, got {len(rows)}"
    assert rows["O1"]["order_total"] == 230.0
    assert rows["O1"]["in_stock_count"] == 2
    assert rows["O1"]["has_out_of_stock"] is True
    assert rows["O2"]["order_total"] == 999.0
    assert rows["O2"]["has_out_of_stock"] is False
    # Empty array folds to the 0D start value; the order survives.
    assert rows["O3"]["order_total"] == 0.0
    assert rows["O3"]["in_stock_count"] == 0
    assert rows["O3"]["has_out_of_stock"] is False
    # Same total as O3, different meaning — exists() tells them apart.
    assert rows["O4"]["order_total"] == 0.0
    assert rows["O4"]["has_out_of_stock"] is True

    print("OK: 230/999/0/0 totals, empty vs all-out-of-stock separated")
    spark.stop()


if __name__ == "__main__":
    main()
