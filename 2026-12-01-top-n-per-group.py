"""Top-N per group: rank the best-selling products inside each category.

Problem: a sales fact table has one row per product per day. The report
needs the top 3 products per category by total revenue — but ties must
not silently drop a product, and a plain ORDER BY ... LIMIT 3 cannot
express "per group" at all.

Technique: window ranking functions over a partition.
  - row_number()  — exactly one row per rank; ties are broken
    arbitrarily, so a tied product can vanish from the top 3.
  - rank()        — tied rows share a rank and the next rank SKIPS
    (1, 1, 3): filtering rank <= 3 can return MORE than 3 rows.
  - dense_rank()  — tied rows share a rank with NO gap (1, 1, 2):
    filtering dense_rank <= 3 returns at most 3 distinct ranks, but
    still more than 3 rows when the cut falls inside a tie.

Lesson: pick the ranking function by what a tie at the cut-off should
do. row_number() guarantees exactly N rows per group (use it when the
report layout is fixed). dense_rank() guarantees no tied product is
dropped (use it when fairness matters more than a fixed row count).
Never use rank() for a top-N filter unless you are happy with the gap
— it is for "who is 1st/2nd/3rd", not for "give me 3 rows".

Run: python 2026-12-01-top-n-per-group.py  (needs a local PySpark)
"""
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

TOP_N = 3


def top_n_per_group(df, group_col, order_col, n=TOP_N):
    """Top n rows per group, ties kept: cut on dense_rank, not row_number."""
    w = Window.partitionBy(group_col).orderBy(F.col(order_col).desc())
    return (df.withColumn("rnk", F.dense_rank().over(w))
              .filter(F.col("rnk") <= n)
              .drop("rnk"))


def exact_n_per_group(df, group_col, order_col, n=TOP_N):
    """Top n rows per group, exactly n rows: row_number cut (ties broken)."""
    w = Window.partitionBy(group_col).orderBy(F.col(order_col).desc())
    return (df.withColumn("rn", F.row_number().over(w))
              .filter(F.col("rn") <= n)
              .drop("rn"))


def main():
    spark = SparkSession.builder.appName("top-n-per-group").getOrCreate()

    # Inline sample data: (category, product, revenue).
    # Audio:    1200, 900, 900, 700, 300 -> dense ranks 1, 2, 2, 3, 4
    # Wearables: 1500, 800, 800, 800, 200 -> dense ranks 1, 2, 2, 2, 3
    sales = spark.createDataFrame([
        ("audio", "headphones", 1200),
        ("audio", "earbuds", 900),
        ("audio", "speaker", 900),
        ("audio", "soundbar", 700),
        ("audio", "mic", 300),
        ("wearables", "watch", 1500),
        ("wearables", "band", 800),
        ("wearables", "ring", 800),
        ("wearables", "glasses", 800),
        ("wearables", "tracker", 200),
    ], ["category", "product", "revenue"])

    top = top_n_per_group(sales, "category", "revenue")
    top.orderBy("category", F.col("revenue").desc()).show(truncate=False)

    # The tie is kept: dense_rank <= 3 returns 4 audio rows (the two
    # 900-revenue products share rank 2, the 700 row is rank 3) and
    # all 5 wearables rows (three 800s share rank 2, the 200 row is
    # rank 3). A fixed-size report would have dropped products.
    audio = {r.product for r in top.filter("category = 'audio'").collect()}
    assert audio == {"headphones", "earbuds", "speaker", "soundbar"}, audio
    wear = {r.product for r in top.filter("category = 'wearables'").collect()}
    assert wear == {"watch", "band", "ring", "glasses", "tracker"}, wear

    # Contrast: row_number gives exactly 3 rows per group — one of the
    # tied products is dropped arbitrarily.
    exact = exact_n_per_group(sales, "category", "revenue")
    assert exact.filter("category = 'audio'").count() == 3
    assert exact.filter("category = 'wearables'").count() == 3
    print("OK: dense_rank keeps ties at the cut-off; row_number gives exactly 3.")
    spark.stop()


if __name__ == "__main__":
    main()
