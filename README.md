# Data Engineering Practice

One small, real problem per day — PySpark, SQL, Delta Lake, Airflow.
Each exercise is a single self-contained file: sample data inline, the
technique in the middle, and the lesson written at the top.

## Exercises

| Date | File | Problem | Technique |
|------|------|---------|-----------|
| 2026-11-19 | `2026-11-19-dedupe-keep-latest.py` | A batch contains the same order twice — keep only the newest version per key before a Delta MERGE | Window `row_number()` partitioned by key, ordered by `updated_at` desc |
| 2026-11-20 | `2026-11-20-sessionize-clickstream.py` | Raw clicks have no session id — derive sessions from a 30-minute inactivity gap | Window `lag()` for the gap, running `sum()` of a session-start flag |
| 2026-11-21 | `2026-11-21-scd2-effective-dates.py` | Address changes arrive as one row per change — build a Type 2 dimension with valid_from / valid_to / is_current | Window `lead()` for the next change date, no self-join |
| 2026-11-22 | `2026-11-22-asof-join-fx-rates.py` | Transactions need the FX rate effective on their date — or the most recent one before it | Range join on `rate_date <= txn_date`, then `row_number()` newest-first, keep rank 1 |
| 2026-11-23 | `2026-11-23-flatten-nested-json.py` | One order row carries an `items` array — flatten it to one row per line item without losing orders with empty or NULL arrays | `explode_outer()` keeps empty/NULL arrays, struct fields via `getField`, then aggregate back per order |
| 2026-11-24 | `2026-11-24-late-arriving-overlap-window.py` | A strict `updated_at > watermark` filter loses rows stamped exactly at the watermark and genuinely late rows — recover them with a reprocessing overlap window | Overlap window `[watermark - 2h, now]`, MERGE + `row_number()` dedupe keeping the latest version per key |
| 2026-11-25 | `2026-11-25-skewed-join-salting.py` | One join key ("WEB") holds 80% of the fact rows, so a plain join funnels everything to a single task — spread it without changing the result | Salt the large side (`hash(event_id) % N`), replicate the small side N times via cross join, join on `(channel, salt)` |
| 2026-11-26 | `2026-11-26-rolling-7day-range-between.py` | A rolling 7-day total built with `rowsBetween(-6, 0)` over-counts whenever dates are missing — it counts rows, not days | `rangeBetween` on `unix_timestamp(date)`, `[-6*86400, 0]`, for a true calendar window |
| 2026-11-27 | `2026-11-27-funnel-conversion.py` | Counting events per funnel step inflates the numbers — repeats, skipped steps and out-of-order events all count as conversions | Per-user first-event time per step via `min(when(...))`, then sequence tests on the timestamps; conversion is a ratio of users |
| 2026-11-28 | `2026-11-28-incremental-load-anti-join.py` | An incremental batch mixes new rows, changed rows and unchanged rows — reprocessing all of it wastes the load, and plain `!=` misses NULL-to-value fixes | `left_anti` join on the key for inserts; inner join + `NOT eqNullSafe(col, col)` per compared column for updates, NULL-safe |
| 2026-11-29 | `2026-11-29-cdc-upsert-with-deletes.py` | A CDC feed carries insert/update/delete ops that arrive out of order — applying them as they arrive lets a stale update win and a superseded delete fire | Dedupe feed to one row per key keeping the highest `seq` via `row_number()`, split by `op`, then target minus touched keys union upserts |
| 2026-11-30 | `2026-11-30-schema-drift-union-by-name.py` | Daily files drift — a column added, one dropped, one renamed — and a positional `union` silently shifts values into the wrong columns | `unionByName(allowMissingColumns=True)` aligns by name, renames normalised before the union, `coalesce` backfills the NULLs the union creates |
| 2026-12-01 | `2026-12-01-top-n-per-group.py` | Top 3 products per category — a tie at the cut-off must not silently drop a product, and `LIMIT 3` cannot express "per group" | `dense_rank()` cut at `<= 3` keeps ties (4–5 rows per group here); `row_number()` gives exactly 3 but drops a tied product arbitrarily |
| 2026-12-02 | `2026-12-02-gap-and-islands.py` | A login log has one row per user per day — find each maximal run of consecutive login days (streak start, end, length) | `date_sub(login_date, row_number())` is constant inside a streak and jumps at every gap — group by that constant, no self-join |
| 2026-12-03 | `2026-12-03-pivot-month-spine.py` | Monthly revenue pivoted by channel — months/channels with no sales vanish from a plain pivot instead of showing 0 | Month spine via `sequence()` + `explode()`, cross join with the channel list, left join facts, `coalesce(revenue, 0)`, then `pivot()` |
| 2026-12-04 | `2026-12-04-quarantine-bad-rows.py` | A raw batch mixes clean rows with defective ones — chained filters re-scan per rule and silently drop the bad rows with no trace | One `rejection_reason` column via `concat_ws` over per-rule `when()`s, split on that column, assert valid + rejected == input |
| 2026-12-05 | `2026-12-05-forward-fill-sensor-readings.py` | Sensor readings have NULL gaps — each must be filled with the sensor's most recent non-NULL value, and `lag()` only reaches one row back | `last_value(reading, ignorenulls=True)` over `rowsBetween(unboundedPreceding, currentRow)` per sensor; leading NULLs stay NULL |
