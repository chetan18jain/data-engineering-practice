"""Day 40 — A WHERE filter on the right table undoes a LEFT JOIN.

Problem
-------
Report every customer with their December order count — including
customers who ordered nothing in December, as 0:

    SELECT c.customer_id, count(o.order_id) AS dec_orders
    FROM customers c
    LEFT JOIN orders o ON o.customer_id = c.customer_id
    WHERE o.order_date >= DATE '2026-12-01'
      AND o.order_date <  DATE '2027-01-01'
    GROUP BY c.customer_id

The report comes back with only the customers who DID order in
December. The LEFT JOIN looks right, the date filter looks right,
and no error is raised — the zero-order customers the report exists
to find are exactly the ones missing.

Lesson
------
A LEFT JOIN pads unmatched left rows with NULLs on the right side.
Then WHERE runs AFTER the join, on the padded rows:
``NULL >= DATE '2026-12-01'`` is NULL, not true, and WHERE keeps
only TRUE — so every padded row is filtered straight back out. A
WHERE condition on a right-table column silently turns the LEFT
JOIN into an inner join (unless the condition explicitly admits
NULLs, e.g. ``o.order_id IS NULL OR ...``, which then also admits
customers whose only orders are outside December — a different
report).

The fix is to put the right-table condition in the ON clause,
where it decides which right rows may match instead of which
joined rows survive:

    LEFT JOIN orders o
      ON o.customer_id = c.customer_id
     AND o.order_date >= DATE '2026-12-01'
     AND o.order_date <  DATE '2027-01-01'

Now a customer with only November orders matches nothing, gets the
NULL padding, and survives to the GROUP BY with count 0. Note
``count(o.order_id)``, not ``count(*)``: count(*) would count the
padded row itself and report 1 for a customer with no orders.

Rule of thumb: conditions on the preserved side go in WHERE;
conditions on the nullable side go in ON, unless you really mean
to drop the padded rows — in which case write the inner join you
mean.

This file mirrors the join in pure Python (NULL padding, WHERE
keeping only TRUE) so both forms run without Spark. The PySpark
form is shown at the bottom.
"""

from datetime import date

CUSTOMERS = ["C1", "C2", "C3", "C4"]
# (customer_id, order_date). C2 ordered only in November, C4 never.
ORDERS = [
    ("C1", date(2026, 12, 3)),
    ("C1", date(2026, 12, 20)),
    ("C2", date(2026, 11, 15)),
    ("C3", date(2026, 12, 31)),
]
DEC_START, JAN_START = date(2026, 12, 1), date(2027, 1, 1)


def left_join(on_extra=lambda order: True):
    """Customers LEFT JOIN orders, NULL-padding unmatched customers.

    ``on_extra`` is an extra ON-clause condition on the order: it
    restricts which orders may match, never which customers appear.
    """
    rows = []
    for customer in CUSTOMERS:
        matched = [o for o in ORDERS
                   if o[0] == customer and on_extra(o)]
        if matched:
            rows.extend((customer, order_date)
                        for _, order_date in matched)
        else:
            rows.append((customer, None))  # the NULL-padded row
    return rows


def in_december(order_date):
    """The date predicate, with SQL three-valued logic: any
    comparison against NULL is NULL, and WHERE keeps only TRUE."""
    if order_date is None:
        return None
    return DEC_START <= order_date < JAN_START


def count_per_customer(rows):
    """count(o.order_id): padded rows contribute 0, not 1."""
    counts = {customer: 0 for customer in CUSTOMERS}
    for customer, order_date in rows:
        if order_date is not None:
            counts[customer] += 1
    return counts


def main() -> None:
    # Broken form: LEFT JOIN first, date filter in WHERE. C2's
    # November order fails the filter, C4's padded row evaluates
    # to NULL — both vanish, exactly like an inner join.
    broken_rows = [(c, d) for c, d in left_join()
                   if in_december(d) is True]
    broken = {c: n for c, n in count_per_customer(broken_rows).items()
              if any(row[0] == c for row in broken_rows)}
    assert broken == {"C1": 2, "C3": 1}, broken

    # Fixed form: the date condition moves into ON. Every customer
    # survives; C2 (November only) and C4 (never) report 0.
    fixed_rows = left_join(on_extra=lambda o: in_december(o[1]) is True)
    fixed = count_per_customer(fixed_rows)
    assert fixed == {"C1": 2, "C2": 0, "C3": 1, "C4": 0}, fixed

    # count(*) instead of count(o.order_id) would report 1 for the
    # padded customers — the other half of the same trap.
    count_star = {c: sum(1 for row in fixed_rows if row[0] == c)
                  for c in CUSTOMERS}
    assert count_star["C4"] == 1 and fixed["C4"] == 0

    print("WHERE on right table:", broken)
    print("condition in ON:     ", fixed)
    print("OK — WHERE dropped the NULL-padded rows; ON keeps them.")


# PySpark form:
#
#   from pyspark.sql import functions as F
#   dec = ((F.col("o.order_date") >= "2026-12-01")
#          & (F.col("o.order_date") < "2027-01-01"))
#   report = (customers.alias("c")
#             .join(orders.alias("o"),
#                   (F.col("o.customer_id") == F.col("c.customer_id"))
#                   & dec,
#                   "left")
#             .groupBy("c.customer_id")
#             .agg(F.count("o.order_id").alias("dec_orders")))
#   # Filtering dec AFTER the join (.where(dec)) is the bug above.

if __name__ == "__main__":
    main()
