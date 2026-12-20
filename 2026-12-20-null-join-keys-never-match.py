"""Day 32 — NULL join keys never match, not even each other.

Problem
-------
Orders must be enriched with the customer's segment. Some orders
are guest checkouts (customer_id NULL) and the customer dimension
also contains one NULL-id row (a "guest" placeholder someone added
so guest orders would still join). The obvious inner join:

    orders.join(customers, "customer_id")

silently drops every guest order. Worse, switching to a LEFT join
keeps the guest orders but leaves their segment NULL — the
placeholder dimension row is never picked up, because in SQL
``NULL = NULL`` is UNKNOWN, not TRUE, and a join condition keeps
only TRUE. A NULL key matches nothing, not even another NULL.

This is the join-side cousin of the NOT IN trap (Day 30): anywhere
equality is the test, NULL is not a value that can be equal.

Concept
-------
Decide what a NULL key *means*, then write that decision explicitly:

1. Guest orders should get the placeholder segment -> join with a
   NULL-safe equality so NULL matches NULL on purpose:

       orders.join(customers,
                   orders.customer_id.eqNullSafe(customers.customer_id),
                   "left")

   SQL spelling: ``ON o.customer_id <=> c.customer_id``
   (Spark) / ``IS NOT DISTINCT FROM`` (standard SQL).

2. Or normalise the key before joining: ``coalesce(customer_id,
   -1)`` on both sides with a real -1 "unknown" dimension row.
   Same effect, and the sentinel also works in GROUP BY / DISTINCT,
   where NULLs *do* group together — note the asymmetry: grouping
   treats NULLs as one group, joining treats them as unmatchable.

What not to do: filter NULL keys out before the join "to clean the
data" — that deletes guest revenue from the report; and do not
rely on row counts reconciling, because an inner join dropping
5% of orders still produces a plausible-looking table.

Sample data (hand-checked)
--------------------------
Orders:    (1, C1, 100) (2, C2, 200) (3, NULL, 50) (4, NULL, 70)
           (5, C9, 30)   -- C9 not in dimension
Customers: (C1, gold) (C2, silver) (NULL, guest)

Inner join on customer_id:        orders 1, 2 only (revenue 300)
Left join on customer_id:         all 5, segments gold/silver/
                                  NULL/NULL/NULL (guest row unused)
Left join eqNullSafe:             all 5, segments gold/silver/
                                  guest/guest/NULL (C9 still NULL:
                                  no dimension row, correctly)
Total revenue is 450 in both left joins; the inner join reports
300 and nothing errors.

Run: python 2026-12-20-null-join-keys-never-match.py
     (the pure-Python mirror runs anywhere; PySpark form needs Spark)
"""

ORDERS = [
    # (order_id, customer_id, amount)
    (1, "C1", 100),
    (2, "C2", 200),
    (3, None, 50),    # guest checkout
    (4, None, 70),    # guest checkout
    (5, "C9", 30),    # customer missing from dimension
]

CUSTOMERS = [
    # (customer_id, segment)
    ("C1", "gold"),
    ("C2", "silver"),
    (None, "guest"),  # placeholder meant for guest orders
]


def sql_equal(a, b):
    """SQL ``a = b``: UNKNOWN (None) if either side is NULL."""
    if a is None or b is None:
        return None
    return a == b


def eq_null_safe(a, b):
    """Spark ``eqNullSafe`` / ``<=>``: NULL equals NULL, deliberately."""
    if a is None or b is None:
        return a is None and b is None
    return a == b


def join_orders(match, how):
    """Join orders to customers with the given key-match predicate.

    ``how`` is "inner" or "left". A row pair joins only when the
    predicate is TRUE — UNKNOWN never joins, exactly as in SQL.
    """
    out = []
    for order_id, customer_id, amount in ORDERS:
        matched = [segment for dim_id, segment in CUSTOMERS
                   if match(customer_id, dim_id) is True]
        if matched:
            out.extend((order_id, segment, amount)
                       for segment in matched)
        elif how == "left":
            out.append((order_id, None, amount))
    return out


def enrich_orders_spark(orders, customers):
    """The real PySpark form: NULL-safe left join.

    ``eqNullSafe`` makes guest orders pick up the NULL-id "guest"
    dimension row, while genuinely unknown customers (C9) still
    come through with a NULL segment for downstream handling.
    """
    return orders.join(
        customers,
        orders["customer_id"].eqNullSafe(customers["customer_id"]),
        "left",
    )


def main() -> None:
    # The root cause in one line: NULL is not equal to NULL.
    assert sql_equal(None, None) is None
    assert eq_null_safe(None, None) is True
    assert eq_null_safe(None, "C1") is False

    inner = join_orders(sql_equal, "inner")
    assert inner == [(1, "gold", 100), (2, "silver", 200)], inner
    assert sum(amount for _, _, amount in inner) == 300

    left = join_orders(sql_equal, "left")
    assert left == [(1, "gold", 100), (2, "silver", 200),
                    (3, None, 50), (4, None, 70),
                    (5, None, 30)], left

    null_safe = join_orders(eq_null_safe, "left")
    assert null_safe == [(1, "gold", 100), (2, "silver", 200),
                         (3, "guest", 50), (4, "guest", 70),
                         (5, None, 30)], null_safe
    assert sum(amount for _, _, amount in null_safe) == 450

    print("inner join:      ", inner)
    print("left join:       ", left)
    print("eqNullSafe left: ", null_safe)
    print("OK: NULL keys match nothing; make NULL-matching explicit.")


if __name__ == "__main__":
    main()
