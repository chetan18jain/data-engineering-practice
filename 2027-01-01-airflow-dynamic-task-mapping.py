"""Day 41 — Airflow dynamic task mapping: one task per discovered file.

Problem
-------
A landing bucket receives a varying number of extract files each day —
sometimes 3, sometimes 300. Each file should load as its own task
instance, so one corrupt file fails (and retries) alone instead of
failing a single loop task that must restart from file one, and so
the loads run in parallel up to the pool limit. Writing one task per
file in the DAG file cannot work: the file list is only known when
the DAG runs, not when Airflow parses it.

Lesson
------
Dynamic task mapping splits the definition into two halves:

    load = load_file.partial(bucket="landing").expand(
        filename=discover_files.output)

``partial()`` fixes the arguments that are the same for every
instance (bucket, credentials, target table). ``expand()`` supplies
the argument that varies; at runtime Airflow creates one mapped task
instance per element of the list — here the XCom output of the
discover task — each with its own ``map_index`` (0, 1, 2, ...).
Mapped instances retry, clear and log independently, and a
downstream task waits for all of them by default.

Three edges worth knowing before they bite:

* An empty list creates ZERO instances. That is a successful
  expansion, not an error — but a downstream task with the default
  ``all_success`` trigger rule is then skipped, because none of its
  upstreams succeeded. If "no files today" must still publish an
  empty report, the downstream needs
  ``trigger_rule="none_failed_min_one_success"`` or an explicit
  empty-check branch (see Day 27).
* The list must be JSON-serialisable XCom data — filenames, ids,
  dates as strings. Passing DataFrames or open connections through
  ``expand()`` fails at runtime; pass the reference, load inside
  the task.
* ``max_active_tis_per_dag`` / pools still apply. Mapping 10,000
  files creates 10,000 instances; cap concurrency on the mapped
  task instead of discovering the limit in production.

This file mirrors the expansion in pure Python (partial = fixed
arguments, expand = one instance per element, map_index = position)
so the behaviour — including the empty-list edge — runs without
Airflow. The Airflow form is shown at the bottom.
"""

from functools import partial


def load_file(bucket, filename, map_index):
    """One mapped instance: load a single discovered file."""
    return {"map_index": map_index, "bucket": bucket,
            "filename": filename, "rows": len(filename) * 10}


def expand(task, **mapped):
    """Mirror of .expand(): one instance per element, in order.

    ``task`` already carries its partial() arguments; ``mapped``
    holds the varying argument as a list. An empty list expands to
    zero instances — no error, and nothing for a downstream
    all_success task to succeed on.
    """
    (arg, values), = mapped.items()
    return [task(**{arg: value}, map_index=i)
            for i, value in enumerate(values)]


def downstream_runs(instances):
    """Default all_success: runs only if >=1 upstream succeeded."""
    return len(instances) > 0


def main():
    # partial() fixes bucket; expand() varies filename per file.
    load = partial(load_file, bucket="landing")
    files = ["sales_01.csv", "sales_02.csv", "returns_01.csv"]
    instances = expand(load, filename=files)

    assert [i["map_index"] for i in instances] == [0, 1, 2]
    assert all(i["bucket"] == "landing" for i in instances)
    assert [i["filename"] for i in instances] == files
    assert downstream_runs(instances)

    # One corrupt file fails alone: its instance is identifiable by
    # map_index/filename and can be cleared without touching the
    # instances that already loaded.
    failed = [i for i in instances
              if i["filename"].startswith("returns")]
    assert [i["map_index"] for i in failed] == [2]

    # The empty-list edge: zero files -> zero instances, expansion
    # succeeds, but a default-trigger downstream is skipped.
    none = expand(load, filename=[])
    assert none == [] and not downstream_runs(none)

    for i in instances:
        print(i)
    print("OK — partial fixes, expand maps, empty list maps to none.")


# Airflow form (TaskFlow):
#
#   @task
#   def discover_files() -> list[str]:
#       return list_landing_bucket()          # JSON-serialisable
#
#   @task(max_active_tis_per_dag=16)          # cap the fan-out
#   def load_file(bucket: str, filename: str): ...
#
#   load_file.partial(bucket="landing").expand(
#       filename=discover_files())
#
#   # If an empty day must still publish, the downstream task needs
#   # trigger_rule="none_failed_min_one_success" — with all_success
#   # it is skipped whenever the expansion produced zero instances.

if __name__ == "__main__":
    main()
