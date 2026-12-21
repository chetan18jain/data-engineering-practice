"""Day 33 — A running total's default frame swallows peer rows.

Problem
-------
Daily revenue with a running total, the obvious window:

    sum(amount).over(Window.orderBy("order_date"))

Two orders share 2026-01-02 (50 and 70). The result gives BOTH of
them the same running total — 220, which already includes the other
row — instead of 150 then 220. Nothing errors, the final total is
right, and every intermediate value on a duplicated date is wrong.
A report sorted by date looks plausible; only a reader who adds the
column up by hand notices.

Concept
-------
When a window has ORDER BY and no explicit frame, the default frame
is not "all rows up to me". It is:

    RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW

RANGE frames are value-based, not row-based: CURRENT ROW in a RANGE
frame means "all rows whose ORDER BY value equals mine" — the peer
group. So every peer sees the whole peer group included, and peers
always share one aggregate value. (With no ORDER BY at all, the
frame is the whole partition.)

Pick the frame that matches the question:

1. Running total per row (each order advances the total):

       Window.orderBy("order_date", "order_id") \\
             .rowsBetween(Window.unboundedPreceding, Window.currentRow)

   ROWS counts physical rows, so peers get different totals. The
   tie-breaker in ORDER BY matters too: without order_id, which of
   the two same-date orders is "first" is arbitrary and can flip
   between runs.

2. Running total per date (end-of-day balance, same for every order
   that day): keep the RANGE default, or say it out loud with
   rangeBetween(Window.unboundedPreceding, Window.currentRow) so
   the next reader knows the shared value is deliberate.

The same trap hides in lag/lead-free cumulative counts and in
avg() over an ordered window: any aggregate over ORDER BY without
a frame is peer-inclusive. first_value/last_value are worse —
last_value over the default frame returns the last peer's value,
not the partition's last value.

Sample data (hand-checked)
--------------------------
Orders: (1, 2026-01-01, 100) (2, 2026-01-02, 50)
        (3, 2026-01-02, 70)  (4, 2026-01-03, 30)

Default RANGE frame: 100, 220, 220, 250   (peers share 220)
ROWS frame:          100, 150, 220, 250   (each row advances it)

Run: python 2026-12-21-window-default-frame-peers.py
     (the pure-Python mirror runs anywhere; PySpark form needs Spark)
"""

ORDERS = [
    # (order_id, order_date, amount)
    (1, "2026-01-01", 100),
    (2, "2026-01-02", 50),
    (3, "2026-01-02", 70),   # peer of order 2: same order_date
    (4, "2026-01-03", 30),
]


def running_total_range_default(orders):
    """Mirror of sum(amount).over(Window.orderBy("order_date")).

    RANGE ... CURRENT ROW includes every peer, so a row's total
    covers all rows with order_date <= its own date.
    """
    return [
        (order_id, sum(amount for _, d, amount in orders if d <= order_date))
        for order_id, order_date, _ in orders
    ]


def running_total_rows_frame(orders):
    """Mirror of ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW.

    Physical rows in (order_date, order_id) order; each row's total
    covers itself and the rows physically before it.
    """
    total, out = 0, []
    for order_id, _date, amount in sorted(orders, key=lambda r: (r[1], r[0])):
        total += amount
        out.append((order_id, total))
    return out


def running_totals_spark(orders):
    """The real PySpark forms: default frame vs explicit ROWS frame."""
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    peer_inclusive = Window.orderBy("order_date")  # RANGE default
    per_row = (Window.orderBy("order_date", "order_id")
               .rowsBetween(Window.unboundedPreceding, Window.currentRow))
    return (orders
            .withColumn("running_range_default",
                        F.sum("amount").over(peer_inclusive))
            .withColumn("running_rows_frame",
                        F.sum("amount").over(per_row)))


def main() -> None:
    range_default = running_total_range_default(ORDERS)
    assert range_default == [(1, 100), (2, 220), (3, 220), (4, 250)], \
        range_default
    # The tell: peer rows share one value, and it already includes
    # the peer that sorts after them.
    assert range_default[1][1] == range_default[2][1] == 220

    rows_frame = running_total_rows_frame(ORDERS)
    assert rows_frame == [(1, 100), (2, 150), (3, 220), (4, 250)], rows_frame

    # Both end at the same grand total — which is why the bug
    # survives reconciliation checks that only compare the total.
    assert range_default[-1][1] == rows_frame[-1][1] == 250

    print("RANGE default (peers share):", range_default)
    print("ROWS frame (per row):       ", rows_frame)
    print("OK: ORDER BY without a frame is RANGE — peers are included.")


if __name__ == "__main__":
    main()
