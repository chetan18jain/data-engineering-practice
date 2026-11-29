"""CDC upsert with deletes: apply a change feed to a target table.

Lesson
------
An incremental batch (yesterday's exercise) only ever adds or
changes rows. A change-data-capture feed is one step harder: each
row also carries an operation — insert, update or **delete** — and
the rows do not arrive in order. Applying the feed as it arrives
is wrong twice over:

  * An older change can arrive after a newer one. A delete at
    sequence 2 that lands after an update at sequence 5 must not
    delete the row — the update is newer and wins.
  * A delete is a key-only instruction. It carries no column
    values, so it cannot go through the same "compare columns"
    logic as an update, and it must be applied after the feed has
    been reduced to one row per key.

So the correct shape is always the same, in this order:

  1. Dedupe the feed to one row per key, keeping the highest
     sequence number: ``row_number()`` partitioned by the key,
     ordered by ``seq`` desc, keep rank 1. Sequence — not arrival
     order — is the authority on which change is latest.
  2. Split the deduped feed by ``op``: ``I``/``U`` rows are upserts,
     ``D`` rows are keys to remove.
  3. Apply: target minus (deleted keys and upserted keys), union
     the upsert rows. An upsert for a key the target has never
     seen is an insert; an upsert for an existing key is an
     update — one branch handles both, which is why this is an
     upsert and not two separate code paths.

Edge cases that fall out for free once the order above is right:

  * A delete for a key that does not exist is a no-op — the
    anti-join simply removes nothing.
  * A delete superseded by a later update never fires, because
    the dedupe in step 1 already discarded it.
  * A key the feed never mentions is untouched, exactly as in
    an incremental load.

The trap, shown below: ``dropDuplicates(["customer_id"])`` keeps
the FIRST row per key in arrival order. Feed order is not
sequence order, so the naive version keeps the stale update for
103 and deletes 104 even though a newer update revived it.

Run:  python 2026-11-29-cdc-upsert-with-deletes.py
"""
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (IntegerType, StringType, StructField,
                               StructType)
from pyspark.sql.window import Window


def main():
    spark = (SparkSession.builder.appName("cdc-upsert-with-deletes")
             .master("local[1]").getOrCreate())
    try:
        schema = StructType([
            StructField("customer_id", IntegerType()),
            StructField("name", StringType()),
            StructField("tier", StringType()),
            StructField("op", StringType()),
            StructField("seq", IntegerType()),
            StructField("arrival", IntegerType()),
        ])

        # Target as it stands today.
        target = spark.createDataFrame([
            (101, "Alice", "Gold", None, 1, 0),
            (102, "Bob", "Silver", None, 1, 0),
            (103, "Carol", "Bronze", None, 1, 0),
            (104, "Dave", "Gold", None, 1, 0),
        ], schema=schema).drop("op", "seq", "arrival")

        # Today's change feed, deliberately out of order:
        #  - 101: update to Platinum, seq 4.
        #  - 102: delete, seq 3 — the only 102 row: Bob goes.
        #  - 105: insert Eve, seq 2.
        #  - 103: update to Silver at seq 2, then to Gold at seq 6 —
        #    the seq-2 row arrives FIRST; only seq 6 must survive.
        #  - 104: delete at seq 2, then an update to Platinum at
        #    seq 5 — the delete is superseded; Dave stays.
        #  - 106: delete for a key that never existed — no-op.
        feed = spark.createDataFrame([
            (103, "Carol", "Silver", "U", 2, 1),
            (101, "Alice", "Platinum", "U", 4, 2),
            (104, None, None, "D", 2, 3),
            (102, None, None, "D", 3, 4),
            (105, "Eve", "Silver", "I", 2, 5),
            (104, "Dave", "Platinum", "U", 5, 6),
            (106, None, None, "D", 1, 7),
            (103, "Carol", "Gold", "U", 6, 8),
        ], schema=schema)

        # Step 1: one row per key, highest seq wins.
        latest = (feed
                  .withColumn("rn", F.row_number().over(
                      Window.partitionBy("customer_id")
                      .orderBy(F.col("seq").desc())))
                  .filter("rn = 1").drop("rn"))

        # Step 2: split by operation.
        upserts = (latest.filter(F.col("op").isin("I", "U"))
                   .select("customer_id", "name", "tier"))
        delete_keys = (latest.filter(F.col("op") == "D")
                       .select("customer_id"))

        # Step 3: target minus every touched key, union the upserts.
        kept = (target
                .join(delete_keys, "customer_id", "left_anti")
                .join(upserts.select("customer_id"), "customer_id",
                      "left_anti"))
        final = kept.unionByName(upserts)

        result = {r["customer_id"]: (r["name"], r["tier"])
                  for r in final.collect()}
        assert result == {
            101: ("Alice", "Platinum"),
            103: ("Carol", "Gold"),
            104: ("Dave", "Platinum"),
            105: ("Eve", "Silver"),
        }, result
        assert 102 not in result, "Bob's delete must land"
        assert 106 not in result, "delete of a missing key is a no-op"

        # The trap, shown: dropDuplicates keeps the FIRST row per
        # key in arrival order. 103's stale Silver (arrival 1)
        # beats its Gold (arrival 8), and 104's delete (arrival 3)
        # beats its Platinum update (arrival 6).
        naive = (feed.orderBy("arrival")
                 .dropDuplicates(["customer_id"])
                 .filter(F.col("op").isin("I", "U"))
                 .select("customer_id", "name", "tier"))
        naive_result = {r["customer_id"]: (r["name"], r["tier"])
                        for r in naive.collect()}
        assert naive_result[103] == ("Carol", "Silver"), naive_result
        assert 104 not in naive_result, \
            "naive dedupe deletes Dave — arrival order is not seq"

        print(f"final: {sorted(result.items())}")
        print("OK: feed of 8 rows dedupes to 5 latest changes — "
              "2 upserts applied, Bob deleted, Dave's stale delete "
              "superseded, missing-key delete a no-op; arrival-order "
              "dedupe would have kept 103 Silver and deleted 104")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
