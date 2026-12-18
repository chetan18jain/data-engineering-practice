"""Day 30 — NOT IN + one NULL = empty result: use NOT EXISTS / anti join.

Problem
-------
Find customers who have never ordered, to send them a win-back mail:

    SELECT customer_id FROM customers
    WHERE customer_id NOT IN (SELECT customer_id FROM orders)

This looks obviously right and returns ZERO rows the moment the
orders table contains even one row with customer_id IS NULL (a guest
checkout, a half-loaded batch, an anonymised record). No error, no
warning — the campaign just mails nobody.

Concept
-------
NOT IN is shorthand for "not equal to ANY of these", i.e. a chain of
<> comparisons joined by AND:

    customer_id <> 101 AND customer_id <> 102 AND customer_id <> NULL

SQL uses three-valued logic: any comparison with NULL is UNKNOWN,
not true and not false. For a customer who truly never ordered,
every real comparison is true, but the one against NULL is UNKNOWN,
and TRUE AND UNKNOWN is UNKNOWN — and WHERE keeps only rows that are
TRUE. So one NULL in the subquery poisons the whole result. (The
mirror trap: IN with a NULL never returns false, only true or
UNKNOWN, which breaks `WHERE NOT (x IN (...))` the same way.)

Two fixes, both immune because they test existence, not equality
against a list:

1. NOT EXISTS — correlated, stops at the first match per customer:

       SELECT c.customer_id FROM customers c
       WHERE NOT EXISTS (SELECT 1 FROM orders o
                         WHERE o.customer_id = c.customer_id)

   The NULL order row simply never equals any customer, so it is
   ignored instead of poisoning everyone.

2. Left anti join (the PySpark idiom):

       customers.join(orders, "customer_id", "left_anti")

   Same semantics: keep left rows with no match on the right. This
   is also what the optimiser turns NOT EXISTS into, and it avoids
   building the distinct list NOT IN needs.

If you must keep NOT IN, filter the NULLs out of the subquery
(``WHERE customer_id IS NOT NULL``) — but that is a patch on a
fragile shape; the next NULL source reopens the bug.

The pure-Python mirror below implements SQL three-valued logic for
NOT IN exactly, so the trap reproduces without a database;
``customers_without_orders`` is the PySpark anti-join form.

Sample data (hand-checked)
--------------------------
Customers: 101, 102, 103, 104. Orders from 101, 103, and one guest
order with customer_id NULL.
Correct answer: 102, 104.
NOT IN answer: [] — the NULL makes every candidate UNKNOWN.
NOT IN with NULL filtered, NOT EXISTS, anti join: [102, 104].

Run: python 2026-12-18-not-in-null-trap.py
     (the Python mirror runs anywhere; the anti join needs PySpark)
"""


def not_in_mirror(customers: list, order_customer_ids: list) -> list:
    """SQL `customer_id NOT IN (SELECT customer_id FROM orders)`.

    Implements three-valued logic: a comparison against NULL is
    UNKNOWN (None); WHERE keeps only TRUE.
    """
    kept = []
    for customer_id in customers:
        comparisons = []
        for other in order_customer_ids:
            if customer_id is None or other is None:
                comparisons.append(None)          # UNKNOWN
            else:
                comparisons.append(customer_id != other)
        # AND of all comparisons, three-valued:
        if any(c is False for c in comparisons):
            result = False
        elif any(c is None for c in comparisons):
            result = None                          # UNKNOWN
        else:
            result = True
        if result is True:                         # WHERE keeps TRUE only
            kept.append(customer_id)
    return kept


def not_exists_mirror(customers: list, order_customer_ids: list) -> list:
    """SQL NOT EXISTS: keep customers no order row matches.

    A NULL order customer_id never equals a customer, so it is
    ignored rather than poisoning the result.
    """
    ordered = {c for c in order_customer_ids if c is not None}
    return [c for c in customers if c not in ordered]


def customers_without_orders(customers, orders):
    """The real PySpark form: left anti join on the key.

    ``customers`` and ``orders`` are DataFrames with a customer_id
    column; orders may contain NULL customer_id rows.
    """
    return customers.join(
        orders.select("customer_id").dropDuplicates(),
        "customer_id", "left_anti")


def main() -> None:
    customers = [101, 102, 103, 104]
    order_customer_ids = [101, 103, None]   # one guest checkout

    # The trap: one NULL in the subquery empties NOT IN entirely.
    assert not_in_mirror(customers, order_customer_ids) == []
    # Without the NULL, NOT IN works — which is why the bug ships:
    # it only appears when the first NULL order lands.
    assert not_in_mirror(customers, [101, 103]) == [102, 104]
    # Patching NOT IN by filtering NULLs also works, but is fragile.
    assert not_in_mirror(
        customers, [c for c in order_customer_ids if c is not None]
    ) == [102, 104]
    # NOT EXISTS / anti join: correct with the NULL present.
    assert not_exists_mirror(customers, order_customer_ids) == [102, 104]

    print("NOT IN (with NULL order):  ",
          not_in_mirror(customers, order_customer_ids))
    print("NOT EXISTS / left_anti:    ",
          not_exists_mirror(customers, order_customer_ids))
    print("OK: one NULL empties NOT IN; existence tests are immune.")


if __name__ == "__main__":
    main()
