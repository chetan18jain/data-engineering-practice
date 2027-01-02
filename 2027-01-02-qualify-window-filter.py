"""Day 42 — SQL QUALIFY: filter on a window function without a subquery.

Problem
-------
"Each customer's largest order" is a window ranking plus a filter
on the rank. In plain SQL the rank cannot be filtered in WHERE —
WHERE runs before window functions are computed, so
``WHERE row_number() OVER (...) = 1`` is an error, and the usual
workaround wraps the query in a subquery/CTE just to filter on the
extra column. People then try to "simplify" it by moving the
condition into WHERE, which silently changes the answer: WHERE
shrinks the pool *before* ranking, QUALIFY filters *after*.

Lesson
------
QUALIFY is to window functions what HAVING is to GROUP BY: a
filter applied after the window is computed, in the same SELECT.

    SELECT order_id, customer_id, amount
    FROM orders
    QUALIFY row_number() OVER (
        PARTITION BY customer_id ORDER BY amount DESC) = 1;

Logical order: FROM/JOIN -> WHERE -> GROUP BY/HAVING -> window
functions -> QUALIFY -> DISTINCT -> ORDER BY/LIMIT. So a WHERE
condition changes which rows compete for rank 1, while QUALIFY
only decides which ranked rows survive. Example below: customer
A's orders are 500 (cancelled) and 300 (completed). Filtering
``status = 'COMPLETED'`` in WHERE makes the 300 rank 1 and it is
returned; ranking first and then requiring rank 1 *and* completed
returns nothing for A — the 500 took rank 1 and was then removed.
Neither is "the" answer; they are different questions, and only
one of them is "largest completed order".

PySpark has no QUALIFY: the equivalent is the explicit two-step —
``withColumn("rn", row_number().over(w)).filter("rn = 1").drop("rn")``
— which is exactly the subquery shape QUALIFY removes in SQL
(Spark SQL, Snowflake, BigQuery and DuckDB support QUALIFY).

This file mirrors the three forms in pure Python so the
WHERE-before-ranking vs QUALIFY-after-ranking difference runs and
asserts without Spark.
"""

ORDERS = [
    {"order_id": 1, "customer_id": "A", "amount": 500,
     "status": "CANCELLED"},
    {"order_id": 2, "customer_id": "A", "amount": 300,
     "status": "COMPLETED"},
    {"order_id": 3, "customer_id": "B", "amount": 200,
     "status": "COMPLETED"},
    {"order_id": 4, "customer_id": "B", "amount": 150,
     "status": "COMPLETED"},
]


def rank(rows):
    """row_number() OVER (PARTITION BY customer ORDER BY amount DESC)."""
    ranked = []
    for customer in sorted({r["customer_id"] for r in rows}):
        pool = sorted((r for r in rows
                       if r["customer_id"] == customer),
                      key=lambda r: -r["amount"])
        ranked += [{**r, "rn": i + 1} for i, r in enumerate(pool)]
    return ranked


def largest_completed_where_first(rows):
    """WHERE status='COMPLETED' shrinks the pool, then rank."""
    return [r for r in rank([r for r in rows
                             if r["status"] == "COMPLETED"])
            if r["rn"] == 1]


def largest_then_require_completed(rows):
    """QUALIFY rn = 1 AND status='COMPLETED': rank over ALL rows."""
    return [r for r in rank(rows)
            if r["rn"] == 1 and r["status"] == "COMPLETED"]


def main():
    # "Largest completed order per customer": filter first, so A's
    # cancelled 500 never competes and the completed 300 is rank 1.
    where_first = largest_completed_where_first(ORDERS)
    assert [(r["customer_id"], r["order_id"]) for r in where_first] \
        == [("A", 2), ("B", 3)]

    # Ranking over every order first: A's rank 1 is the cancelled
    # 500, so requiring completed after ranking drops A entirely.
    # Same rows, same rank function — the filter's position in the
    # logical order is the whole difference.
    qualify_after = largest_then_require_completed(ORDERS)
    assert [(r["customer_id"], r["order_id"]) for r in qualify_after] \
        == [("B", 3)]

    for r in where_first:
        print(r)
    print("OK — WHERE filters before ranking, QUALIFY after.")


# SQL form (Spark SQL / Snowflake / BigQuery / DuckDB):
#
#   -- largest completed order per customer: WHERE first
#   SELECT order_id, customer_id, amount
#   FROM orders
#   WHERE status = 'COMPLETED'
#   QUALIFY row_number() OVER (
#       PARTITION BY customer_id ORDER BY amount DESC) = 1;
#
# PySpark equivalent (no QUALIFY — explicit rank, filter, drop):
#
#   w = Window.partitionBy("customer_id").orderBy(F.desc("amount"))
#   (orders.filter("status = 'COMPLETED'")
#          .withColumn("rn", F.row_number().over(w))
#          .filter("rn = 1").drop("rn"))

if __name__ == "__main__":
    main()
