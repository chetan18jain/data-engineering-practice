"""Schema drift: union daily files whose columns changed mid-week.

Lesson
------
A lakehouse rarely receives the same schema twice. On Monday the
orders file has ``(order_id, customer_id, amount)``; on Wednesday
the source adds a ``channel`` column; on Friday it drops
``customer_id`` and renames ``amount`` to ``total``. The naive
``union`` aligns rows **by position**, so Wednesday's ``channel``
value silently lands in Friday's ``amount`` slot and the load
"works" with garbage in it. The fix has three parts, always in
this order:

  1. ``unionByName(allowMissingColumns=True)`` aligns by column
     **name**, not position, and fills columns a file lacks with
     NULL instead of failing. Without ``allowMissingColumns`` the
     union throws as soon as one file is missing a column.
  2. Backfill the NULLs the union created: a missing ``channel``
     means "unknown source", not "no channel" — ``coalesce`` it to
     ``'unknown'``; a missing ``customer_id`` stays NULL only
     because the source stopped sending it, and downstream
     consumers must know that.
  3. Normalise renames **before** the union (``amount`` -> ``total``)
     so the same measure never arrives under two names — a union
     by name cannot know two different names mean the same thing.

The trap, shown below: plain ``union`` on files with different
column orders runs without error and silently shifts values into
the wrong columns — a numeric ``region_code`` inserted second
lands in ``customer_id``. Positional union is only safe when every
file has exactly the same columns in exactly the same order, which
is exactly the guarantee a drifting source no longer gives you.

Run:  python 2026-11-30-schema-drift-union-by-name.py
"""
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (DoubleType, IntegerType, StringType,
                               StructField, StructType)


def main():
    spark = (SparkSession.builder.appName("schema-drift-union-by-name")
             .master("local[1]").getOrCreate())
    try:
        # Monday: the original schema.
        monday = spark.createDataFrame([
            (1, 101, 25.0),
            (2, 102, 40.0),
        ], ["order_id", "customer_id", "amount"])

        # Wednesday: a new column appears, order shuffled.
        wednesday = spark.createDataFrame([
            (3, "WEB", 103, 15.0),
            (4, "STORE", 104, 60.0),
        ], ["order_id", "channel", "customer_id", "amount"])

        # Friday: customer_id gone, amount renamed to total.
        friday = spark.createDataFrame([
            (5, "WEB", 90.0),
            (6, "APP", 12.0),
        ], ["order_id", "channel", "total"])

        # Step 3 first: normalise the rename before the union.
        friday = friday.withColumnRenamed("total", "amount")

        # Step 1: union by name; missing columns become NULL.
        unified = (monday
                   .unionByName(wednesday, allowMissingColumns=True)
                   .unionByName(friday, allowMissingColumns=True))

        # Step 2: backfill the NULLs the union created.
        unified = unified.withColumn(
            "channel", F.coalesce(F.col("channel"), F.lit("unknown")))

        result = [(r["order_id"], r["customer_id"], r["amount"],
                   r["channel"])
                  for r in unified.orderBy("order_id").collect()]
        assert result == [
            (1, 101, 25.0, "unknown"),
            (2, 102, 40.0, "unknown"),
            (3, 103, 15.0, "WEB"),
            (4, 104, 60.0, "STORE"),
            (5, None, 90.0, "WEB"),
            (6, None, 12.0, "APP"),
        ], result
        assert unified.columns == ["order_id", "customer_id",
                                    "amount", "channel"], unified.columns

        # The trap, shown: plain union aligns by position. A file
        # that inserts a new column in the middle shifts every
        # column after it — with matching types Spark runs it
        # without complaint. Here the source added a numeric
        # region_code (7 = WEB) as its second column; positionally
        # unioned against Monday's (order_id, customer_id, amount)
        # it lands in customer_id.
        wednesday_swapped = spark.createDataFrame([
            (3, 7, 15.0),
            (4, 7, 60.0),
        ], ["order_id", "region_code", "amount"])
        shifted = monday.union(wednesday_swapped)
        bad = [(r["order_id"], r["customer_id"], r["amount"])
               for r in shifted.orderBy("order_id").collect()]
        assert bad[2] == (3, 7, 15.0), bad
        print(f"positional union misplaces values: {bad[2]} "
              "(region_code 7 silently landed in customer_id)")

        print(f"unified {unified.count()} rows across 3 schemas: "
              f"{sorted(set(r['channel'] for r in unified.collect()))}")
        print("OK: unionByName + allowMissingColumns aligns by name, "
              "NULLs backfilled to 'unknown', rename normalised first; "
              "positional union silently shifts columns")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
