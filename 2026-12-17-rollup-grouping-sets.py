"""Day 29 — ROLLUP subtotals: a NULL that means "all" vs a NULL that
means "unknown".

Problem
-------
A sales report needs three levels in one result: revenue per
(region, channel), a subtotal per region, and the grand total. The
obvious approach is three GROUP BY queries glued with UNION ALL —
three scans, three chances for the levels to drift apart (one query
gets a filter the others miss), and a column-ordering dance to line
the levels up.

Concept
-------
GROUP BY ROLLUP(region, channel) computes all three levels in one
pass: (region, channel), then (region), then (). The aggregated-away
columns come back NULL in the subtotal rows:

    SELECT region, channel, sum(amount) AS revenue,
           grouping(region) AS g_region,
           grouping(channel) AS g_channel
    FROM sales
    GROUP BY ROLLUP(region, channel)

The trap: a subtotal NULL is indistinguishable from a DATA NULL by
value alone. If some sales genuinely have channel IS NULL (unknown
channel), the detail row (North, NULL, 30) and the North subtotal
(North, NULL, 250) look like the same kind of row — a downstream
filter on `channel IS NULL` silently mixes detail and subtotal and
double-counts. grouping(col) is the disambiguator: it returns 1 when
the column was aggregated away in that row (a subtotal NULL) and 0
when the NULL came from the data. Label levels with it, never by
testing the value:

    CASE WHEN grouping(region) = 1 THEN 'ALL REGIONS'
         WHEN grouping(channel) = 1 THEN region || ' total'
         ELSE region || ' / ' || coalesce(channel, 'unknown')
    END

Two more details:

1. ROLLUP is hierarchical: ROLLUP(a, b) gives (a, b), (a), () — it
   never gives (b) alone. For every combination use CUBE(a, b);
   for an explicit list, GROUPING SETS ((a, b), (a), (b), ()).
   ROLLUP is exactly GROUPING SETS with the prefix sets.
2. Column order in ROLLUP is the hierarchy: ROLLUP(region, channel)
   subtotals by region; ROLLUP(channel, region) subtotals by
   channel instead. Same columns, different report.

The pure-Python mirror below implements ROLLUP(region, channel)
with the grouping flags and runs anywhere; ``rollup_revenue`` is the
Spark SQL form used in a real job.

Sample data (hand-checked)
--------------------------
North/web 100, North/web 50, North/store 70, North/NULL 30,
South/web 80, South/store 20.
Detail:    North/web 150, North/store 70, North/NULL 30 (g=0,0),
           South/web 80, South/store 20.
Subtotal:  North/NULL 250 (g_channel=1), South/NULL 100.
Grand:     NULL/NULL 350 (g_region=1, g_channel=1).
Note North has TWO rows with channel NULL: 30 is real data
(grouping=0), 250 is the subtotal (grouping=1).

Run: python 2026-12-17-rollup-grouping-sets.py
     (the Python mirror runs anywhere; rollup_revenue needs PySpark)
"""


def rollup_mirror(sales: list) -> list:
    """ROLLUP(region, channel) over [(region, channel, amount)].

    Returns [(region, channel, revenue, g_region, g_channel)] —
    detail rows first, then region subtotals, then the grand total,
    mirroring the SQL grouping() flags.
    """
    detail, by_region, grand = {}, {}, 0
    for region, channel, amount in sales:
        detail[(region, channel)] = detail.get((region, channel), 0) + amount
        by_region[region] = by_region.get(region, 0) + amount
        grand += amount
    rows = [(r, c, total, 0, 0)
            for (r, c), total in sorted(
                detail.items(), key=lambda kv: (kv[0][0], kv[0][1] or ""))]
    rows += [(r, None, total, 0, 1) for r, total in sorted(by_region.items())]
    rows.append((None, None, grand, 1, 1))
    return rows


def rollup_revenue(spark):
    """The real Spark SQL. ``sales`` is a temp view with columns
    region, channel, amount; channel may be NULL in the data."""
    return spark.sql("""
        SELECT region, channel, sum(amount) AS revenue,
               grouping(region) AS g_region,
               grouping(channel) AS g_channel
        FROM sales
        GROUP BY ROLLUP(region, channel)
        ORDER BY g_region, region, g_channel, channel
    """)


def main() -> None:
    sales = [
        ("North", "web", 100),
        ("North", "web", 50),
        ("North", "store", 70),
        ("North", None, 30),    # genuinely unknown channel
        ("South", "web", 80),
        ("South", "store", 20),
    ]
    rows = rollup_mirror(sales)

    # Detail level, including the data-NULL row (grouping flags 0,0).
    assert ("North", "web", 150, 0, 0) in rows, rows
    assert ("North", None, 30, 0, 0) in rows, rows
    assert ("South", "store", 20, 0, 0) in rows, rows
    # Region subtotals: channel NULL but grouping(channel)=1 — the
    # flag, not the NULL, is what marks these as subtotals.
    assert ("North", None, 250, 0, 1) in rows, rows
    assert ("South", None, 100, 0, 1) in rows, rows
    # Grand total last, both flags set.
    assert rows[-1] == (None, None, 350, 1, 1), rows
    # 5 detail + 2 subtotals + 1 grand total; levels reconcile.
    assert len(rows) == 8, rows
    assert sum(r[2] for r in rows if r[3] == 0 and r[4] == 0) == 350
    assert sum(r[2] for r in rows if r[4] == 1 and r[3] == 0) == 350

    for region, channel, revenue, g_region, g_channel in rows:
        level = ("grand total" if g_region else
                 "region total" if g_channel else "detail")
        print(f"{region or 'ALL':>5} | {channel or '-':>5} | "
              f"{revenue:>4} | {level}")
    print("OK: one ROLLUP pass, grouping() separates subtotal NULLs "
          "from data NULLs.")


if __name__ == "__main__":
    main()
