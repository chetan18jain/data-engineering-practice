"""Gap-and-islands: find each user's consecutive-day login streaks.

Problem: a login log has one row per user per day they logged in.
The report needs each streak — the maximal run of consecutive days
a user logged in — with its start date, end date and length. A plain
GROUP BY user collapses all days into one row, and a self-join
compares every day with every other day. The streaks are the
"islands" hidden inside the gaps.

Technique: the classic date-minus-row-number trick.
  - Number each user's login days in order: row_number() over
    (partition by user order by login_date) = 1, 2, 3, ...
  - Subtract that number of days from the login date:
    date_sub(login_date, row_number).
  - Inside one streak the date advances by 1 and the row number
    advances by 1, so the difference stays CONSTANT. When a day is
    skipped, the difference jumps — a new island starts.
  - Group by (user, that constant) and take min/max/count: one row
    per streak, no self-join, one window pass.

Lesson: when a pattern is "consecutive", look for a quantity that is
constant inside the pattern and changes at the boundary. Here the
invariant is login_date - row_number. The same trick works for
consecutive integers, sequential ids, or any evenly-spaced series —
subtract the sequence index and group by what remains. It fails
silently if the input has duplicate (user, date) rows (two rows on
the same day break the 1-day-per-step arithmetic), so dedupe first.

Run: python 2026-12-02-gap-and-islands.py  (needs a local PySpark)
"""
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window


def login_streaks(df):
    """One row per consecutive-day login streak: user, start, end, days."""
    days = df.dropDuplicates(["user_id", "login_date"])
    w = Window.partitionBy("user_id").orderBy("login_date")
    numbered = days.withColumn("rn", F.row_number().over(w))
    grouped = numbered.withColumn(
        "island", F.date_sub(F.col("login_date"), F.col("rn")))
    return (grouped.groupBy("user_id", "island")
            .agg(F.min("login_date").alias("streak_start"),
                 F.max("login_date").alias("streak_end"),
                 F.count("*").alias("streak_days"))
            .drop("island")
            .orderBy("user_id", "streak_start"))


def main():
    spark = SparkSession.builder.appName("gap-and-islands").getOrCreate()

    # Inline sample data: (user, login date).
    # ana:  2026-11-01..03 (3-day streak), 2026-11-05..06 (2-day streak)
    # ben:  2026-11-02..06 (5-day streak, no gaps)
    # cy:   2026-11-01 alone, then 2026-11-04 alone (two 1-day streaks)
    # Note the duplicate (ana, 2026-11-02): dedupe must absorb it.
    logins = spark.createDataFrame([
        ("ana", "2026-11-01"), ("ana", "2026-11-02"), ("ana", "2026-11-02"),
        ("ana", "2026-11-03"), ("ana", "2026-11-05"), ("ana", "2026-11-06"),
        ("ben", "2026-11-02"), ("ben", "2026-11-03"), ("ben", "2026-11-04"),
        ("ben", "2026-11-05"), ("ben", "2026-11-06"),
        ("cy", "2026-11-01"), ("cy", "2026-11-04"),
    ], ["user_id", "login_date"]).withColumn(
        "login_date", F.to_date("login_date"))

    streaks = login_streaks(logins)
    streaks.show(truncate=False)

    rows = {(r.user_id, str(r.streak_start), str(r.streak_end), r.streak_days)
            for r in streaks.collect()}
    assert rows == {
        ("ana", "2026-11-01", "2026-11-03", 3),
        ("ana", "2026-11-05", "2026-11-06", 2),
        ("ben", "2026-11-02", "2026-11-06", 5),
        ("cy", "2026-11-01", "2026-11-01", 1),
        ("cy", "2026-11-04", "2026-11-04", 1),
    }, rows
    print("OK: 5 streaks found — date_sub(login_date, row_number) is "
          "constant inside a streak and jumps at every gap.")
    spark.stop()


if __name__ == "__main__":
    main()
