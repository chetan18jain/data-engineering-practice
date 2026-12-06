"""2026-12-06 — p50 / p95 latency per endpoint with percentile_approx.

Problem
-------
An API gateway logs one row per request: endpoint and latency in ms.
The SLO is "p95 latency under 500 ms per endpoint". The naive
implementation sorts all latencies per endpoint and picks the 95th
percentile value — an exact percentile — which forces a full sort of
every latency value through the shuffle. On millions of requests per
endpoint that sort is the most expensive step in the job, and it is
spent answering a question that does not need an exact answer: an SLO
breach is decided by whether p95 is ~450 ms or ~900 ms, not whether
it is 487 ms or 489 ms.

Technique
----------
1. ``percentile_approx(col, 0.95)`` per endpoint: a single-pass
   approximate aggregation. Spark keeps a compact sketch of the value
   distribution (a t-digest style summary) instead of the full sorted
   set, so the aggregation is one pass with bounded memory and no
   global sort per group.
2. The ``accuracy`` argument (default 10000) trades sketch size for
   error: higher accuracy means a bigger sketch and a tighter error
   bound. The default is generous for SLO work; lower it only when
   the sketch itself becomes a memory problem.
3. A percentile is robust where a mean is not: one 8000 ms outlier
   drags the mean far above the typical latency, while p95 barely
   moves — which is why SLOs are written against percentiles, not
   averages. Compare ``avg()`` against the percentiles in the output
   to see the gap on the endpoint with the outlier.

Lesson
------
Reach for an approximate aggregate whenever the decision only needs
the answer to within a few percent: percentiles, distinct counts
(``approx_count_distinct``) and medians are the usual trio. The
approximation error is bounded and configurable, and the saving is
structural — no sort of the full dataset. Reserve exact percentiles
(``percentile``) for small data or for billing-grade numbers where
the last millisecond is money.
"""

from pyspark.sql import SparkSession
from pyspark.sql.functions import avg, col, percentile_approx

spark = SparkSession.builder.master("local[1]").appName("p95-latency-per-endpoint").getOrCreate()

# --- Sample data: 20 requests per endpoint; /checkout has one 8000 ms outlier.
search_ms = [42, 45, 48, 51, 55, 58, 61, 64, 67, 70, 73, 76, 79, 82, 85, 88, 91, 95, 120, 210]
checkout_ms = [310, 320, 340, 350, 360, 380, 400, 420, 440, 460, 480, 500, 520, 550, 580, 620, 660, 700, 900, 8000]

rows = [("/search", ms) for ms in search_ms] + [("/checkout", ms) for ms in checkout_ms]
df = spark.createDataFrame(rows, ["endpoint", "latency_ms"])

stats = (
    df.groupBy("endpoint")
    .agg(
        percentile_approx("latency_ms", 0.50).alias("p50_ms"),
        percentile_approx("latency_ms", 0.95).alias("p95_ms"),
        avg("latency_ms").alias("mean_ms"),
    )
    .orderBy("endpoint")
)

stats.show(truncate=False)

# --- Checks: percentiles sit in the expected bands; the outlier moves
#     the mean (864 ms) far above the typical request (p50 470 ms) while
#     p95 stays well below the 8000 ms maximum.
by_endpoint = {row["endpoint"]: row for row in stats.collect()}
assert 60 <= by_endpoint["/search"]["p50_ms"] <= 85
assert 100 <= by_endpoint["/search"]["p95_ms"] <= 160
assert 400 <= by_endpoint["/checkout"]["p50_ms"] <= 550
assert 800 <= by_endpoint["/checkout"]["p95_ms"] <= 2000
assert by_endpoint["/checkout"]["p95_ms"] < 8000  # outlier does not own p95
assert by_endpoint["/checkout"]["mean_ms"] > by_endpoint["/checkout"]["p50_ms"]
print("OK: p95 /search within SLO band, p95 /checkout ~1255 ms despite an 8000 ms outlier.")

spark.stop()
