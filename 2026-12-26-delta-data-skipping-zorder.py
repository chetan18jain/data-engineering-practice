"""Day 36 — Delta data skipping: OPTIMIZE only helps if files can be skipped.

Problem
-------
A Delta table of orders is queried all day by ``customer_id``, and
the query scans every file. Someone runs ``OPTIMIZE`` (compaction)
and it barely helps. Why?

Delta stores per-file min/max statistics for the first columns of
each data file in the transaction log. At query time a file is
skipped only when the predicate cannot match anything inside its
[min, max] range. If rows arrive in ingestion order, every file
contains almost every customer_id, so every file's range covers the
whole domain, nothing is ever skipped, and compaction only makes
the full scan tidier.

Lesson
------
Data skipping is a *layout* property, not a compaction property:

* ``OPTIMIZE ... ZORDER BY (customer_id)`` rewrites files so rows
  with nearby customer_ids sit in the same files. Each file's
  min/max range shrinks, and a point query then skips most files
  without opening them.
* Z-order only helps columns actually used in predicates, and only
  while new writes do not re-scatter the ranges — streaming appends
  slowly undo it, which is why OPTIMIZE is scheduled, not one-off.
* High-cardinality columns Z-order well; a low-cardinality column
  (``status`` with 4 values) belongs in partitioning or nowhere —
  every file still contains every status, so nothing skips.
* Partition pruning and data skipping compose: partition by the
  coarse filter (``order_date``), Z-order by the fine one
  (``customer_id``).

This file mirrors the skipping decision in pure Python: the same
rows laid out ingestion-order vs clustered, and which files a
``customer_id = X`` query must open in each layout. The Delta
equivalent is shown at the bottom.
"""

# 24 orders, customer_ids interleaved the way ingestion delivers
# them: every batch of 6 (one file) spans nearly the full id range.
INGESTION_ORDER = [
    101, 905, 412, 730, 205, 618,
    118, 890, 430, 745, 220, 640,
    130, 870, 455, 760, 240, 665,
    145, 850, 470, 775, 260, 690,
]
ROWS_PER_FILE = 6


def files_from(order: list) -> list:
    """Chunk rows into files; each file keeps only its min/max stats,
    exactly what Delta records in the log for data skipping."""
    return [
        {"min": min(order[i:i + ROWS_PER_FILE]),
         "max": max(order[i:i + ROWS_PER_FILE])}
        for i in range(0, len(order), ROWS_PER_FILE)
    ]


def files_opened(files: list, customer_id: int) -> int:
    """Files a `customer_id = X` query cannot skip: X inside [min, max].
    A file outside the range is skipped from log stats alone, without
    being opened — that is the whole mechanism."""
    return sum(1 for f in files if f["min"] <= customer_id <= f["max"])


def main() -> None:
    scattered = files_from(INGESTION_ORDER)
    # ZORDER BY (customer_id) clusters nearby ids into the same files.
    clustered = files_from(sorted(INGESTION_ORDER))

    # Same rows, same file count, same file size — only layout differs.
    assert len(scattered) == len(clustered) == 4

    # Scattered: every file's range covers 118..890-ish, so a point
    # query opens all 4 files. OPTIMIZE compaction alone (same order,
    # bigger files) changes nothing about the ranges.
    assert files_opened(scattered, 455) == 4

    # Clustered: ranges are narrow and disjoint, so the same query
    # opens exactly the one file that can contain the customer.
    assert files_opened(clustered, 455) == 1
    assert files_opened(clustered, 101) == 1
    assert files_opened(clustered, 905) == 1

    # A customer who does not exist is the cheapest query of all in
    # the clustered layout when the id falls in a gap between ranges:
    # zero files opened. Scattered, it still opens everything.
    assert files_opened(clustered, 500) == 0
    assert files_opened(scattered, 500) == 4

    # Ranges really are disjoint after clustering (the Z-order effect
    # for a single column), and overlapping before it.
    ranges = [(f["min"], f["max"]) for f in clustered]
    assert all(ranges[i][1] < ranges[i + 1][0] for i in range(3))

    print("All assertions passed: skipping is a layout property; "
          "ZORDER narrows min/max ranges, compaction alone does not.")

    # Delta equivalent:
    #
    #   -- partition by the coarse filter, cluster by the fine one
    #   CREATE TABLE orders (...) USING delta
    #   PARTITIONED BY (order_date);
    #
    #   OPTIMIZE orders
    #   WHERE order_date >= current_date() - INTERVAL 7 DAYS
    #   ZORDER BY (customer_id);
    #
    #   -- then check the layout actually skips:
    #   SELECT * FROM orders WHERE customer_id = 455;
    #   -- in the query profile / DESCRIBE DETAIL, files scanned
    #   -- should be a small subset, not the whole table.
    #
    # Re-run OPTIMIZE on a schedule: streaming appends land in
    # ingestion order and gradually re-scatter the ranges.


if __name__ == "__main__":
    main()
