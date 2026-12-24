"""Day 35 — Airflow catchup: a run processes its interval, not "today".

Problem
-------
A daily DAG with ``start_date=2026-12-18`` is first unpaused on
2026-12-23. Two surprises follow:

1. Airflow immediately creates FIVE runs, not one. With the default
   ``catchup=True`` it backfills every schedule interval that has
   already ended since ``start_date`` — each run's logical date is
   the START of its interval, and a run is only created once its
   interval has ENDED (the 2026-12-22 run appears after midnight
   ending 2026-12-23, not at the start of the 22nd).
2. If the task filters with ``datetime.now()`` / ``CURRENT_DATE``
   instead of the run's data interval, all five catchup runs process
   the same "today" slice: four days are never loaded and one day
   is loaded five times. The same bug makes a manual backfill or a
   cleared-and-rerun task silently load the wrong day.

Lesson
------
A DagRun owns a half-open data interval
``[data_interval_start, data_interval_end)`` — for ``@daily``,
``[logical_date, logical_date + 1 day)``. Tasks must read the
interval from the context (``{{ data_interval_start }}`` /
``{{ data_interval_end }}``, or ``{{ ds }}`` for the logical date)
and filter half-open::

    WHERE event_ts >= '{{ data_interval_start }}'
      AND event_ts <  '{{ data_interval_end }}'

Half-open matters: an event exactly at midnight belongs to exactly
one day. ``BETWEEN start AND end`` (inclusive both ends) counts
that boundary event in two consecutive runs.

``catchup=False`` skips the backlog and creates only the latest
completed interval — right for a DAG that only ever needs the most
recent slice, wrong for a historical load. Either way the choice
should be deliberate, and ``max_active_runs`` caps how many
catchup runs execute in parallel so a long backlog does not flood
the warehouse on first unpause.

This file mirrors the mechanics in pure Python (no Airflow needed):
interval generation, catchup on/off, and half-open filtering of
events including the midnight boundary. The Airflow equivalent is
shown at the bottom.
"""
from datetime import datetime, timedelta

START_DATE = datetime(2026, 12, 18)
UNPAUSED_AT = datetime(2026, 12, 23, 9, 0)   # DAG first switched on
DAY = timedelta(days=1)


def completed_intervals(start: datetime, now: datetime) -> list:
    """Daily [start, end) intervals that have ENDED by ``now``.

    A run for an interval is created at the interval's end, so the
    interval containing ``now`` is not in the list yet.
    """
    intervals = []
    interval_start = start
    while interval_start + DAY <= now:
        intervals.append((interval_start, interval_start + DAY))
        interval_start += DAY
    return intervals


def runs_created(catchup: bool) -> list:
    """Logical dates (interval starts) of the runs Airflow creates
    when the DAG is unpaused: every completed interval with
    catchup, only the latest one without."""
    intervals = completed_intervals(START_DATE, UNPAUSED_AT)
    if not intervals:
        return []
    return intervals if catchup else intervals[-1:]


def events_in_interval(events: list, interval: tuple) -> list:
    """Half-open filter: start inclusive, end exclusive — the
    boundary event belongs to the interval it starts, never both."""
    start, end = interval
    return [ts for ts in events if start <= ts < end]


def main() -> None:
    # Catchup (the default): unpausing on the 23rd creates runs for
    # the five intervals that have ended — logical dates 18th..22nd.
    # There is no run for the 23rd yet; its interval ends at the
    # midnight starting the 24th.
    catchup_runs = runs_created(catchup=True)
    assert [s.day for s, _ in catchup_runs] == [18, 19, 20, 21, 22]

    # catchup=False: only the latest completed interval runs. The
    # 18th-21st slices are simply never loaded unless backfilled.
    assert [s.day for s, _ in runs_created(catchup=False)] == [22]

    # Events, including one exactly on the 20th/21st midnight
    # boundary and one in the still-open 23rd interval.
    events = [
        datetime(2026, 12, 18, 10, 0),
        datetime(2026, 12, 20, 23, 59),
        datetime(2026, 12, 21, 0, 0),    # boundary: belongs to 21st
        datetime(2026, 12, 22, 12, 0),
        datetime(2026, 12, 23, 8, 0),    # interval not ended: no run
    ]
    per_run = {s.day: events_in_interval(events, (s, e))
               for s, e in catchup_runs}
    assert per_run[18] == [events[0]]
    assert per_run[19] == []
    assert per_run[20] == [events[1]]          # boundary NOT here
    assert per_run[21] == [events[2]]          # ...it is here, once
    assert per_run[22] == [events[3]]
    # Every event in a completed interval is loaded exactly once;
    # the 23rd event waits for its run tomorrow.
    loaded = [ts for day_events in per_run.values() for ts in day_events]
    assert sorted(loaded) == events[:4]

    # The now() bug, for contrast: five catchup runs each filtering
    # on "today" (the 23rd) would load the 23rd slice five times
    # and the 18th-22nd slices never.
    today = (datetime(2026, 12, 23), datetime(2026, 12, 24))
    assert all(events_in_interval(events, today) == [events[4]]
               for _ in catchup_runs)

    print("All assertions passed: runs own half-open intervals; "
          "catchup backfills ended intervals, now() breaks it.")

    # Airflow equivalent:
    #
    #   with DAG(
    #       dag_id="daily_orders",
    #       schedule="@daily",
    #       start_date=datetime(2026, 12, 18),
    #       catchup=True,          # deliberate: backfill on unpause
    #       max_active_runs=2,     # cap catchup parallelism
    #   ) as dag:
    #       load = BashOperator(
    #           task_id="load_orders",
    #           bash_command=(
    #               "python load.py "
    #               "--from '{{ data_interval_start }}' "
    #               "--to '{{ data_interval_end }}'"),  # half-open
    #       )
    #   # load.py filters: event_ts >= from AND event_ts < to
    #   # {{ ds }} is the logical date (interval start), never today.


if __name__ == "__main__":
    main()
