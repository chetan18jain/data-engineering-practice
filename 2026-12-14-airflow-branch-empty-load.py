"""Day 26 — Airflow branching: an empty extract must not look like a load.

Problem
-------
A daily pipeline is extract -> load -> publish. Some days the source
legitimately sends zero rows (a holiday, an upstream outage that
produced an empty file). Two failure modes hide here:

1. Load runs on zero rows and "succeeds", publish then overwrites
   yesterday's good table with an empty one.
2. You branch around the load, but the publish task downstream of
   the branch never runs at all — Airflow marks it skipped, and a
   skipped publish looks exactly like a successful day in the UI
   unless someone reads the task states.

Concept
-------
BranchPythonOperator picks ONE downstream task_id to run; every
other direct downstream is marked skipped. The branch decision is a
plain Python function returning a task_id, so it can be unit-tested
without Airflow:

    def choose_path(row_count):
        return "load" if row_count > 0 else "alert_empty"

The join task after the branch is where trigger rules earn their
keep. The default trigger_rule="all_success" means "run only if
every upstream succeeded" — but a skipped branch leg is not a
success, so the join would be skipped on BOTH paths. The join needs
trigger_rule="none_failed_min_one_success": run when at least one
upstream succeeded and none failed, i.e. exactly one branch leg ran
cleanly. (The older spelling "one_success" also runs if one leg
succeeded while another failed — wrong here, because a failed load
must not publish.)

So the shape is:

    extract -> check_rows (branch) -> load --------+
                                    -> alert_empty -+-> publish
    publish: trigger_rule="none_failed_min_one_success"

On an empty day, alert_empty succeeds, load is skipped, publish
still runs — and publish itself should be a no-op guard or a
"keep yesterday's table" step, never an overwrite with zero rows.
Branching decides the path; it does not make the empty path safe
by itself.

Sample data (hand-checked)
--------------------------
row_count 1200 -> "load";  row_count 0 -> "alert_empty";
row_count -1 (a broken count query) -> ValueError, because a
negative count is a bug, not an empty day, and silently treating
it as empty would hide it.

Run: python 2026-12-14-airflow-branch-empty-load.py
     (the decision logic runs anywhere; build_dag() needs Airflow)
"""


def choose_path(row_count: int) -> str:
    """Return the task_id the branch should take for this extract."""
    if row_count < 0:
        raise ValueError(f"row_count cannot be negative: {row_count}")
    return "load" if row_count > 0 else "alert_empty"


def build_dag():
    """The DAG shape described above (requires apache-airflow)."""
    from datetime import datetime

    from airflow import DAG
    from airflow.operators.empty import EmptyOperator
    from airflow.operators.python import BranchPythonOperator

    def _check(**context):
        # In production the count comes from the extract task via XCom.
        return choose_path(context["ti"].xcom_pull(task_ids="extract"))

    with DAG(
        dag_id="daily_load_with_empty_guard",
        start_date=datetime(2026, 12, 14),
        schedule="@daily",
        catchup=False,
    ) as dag:
        extract = EmptyOperator(task_id="extract")
        check_rows = BranchPythonOperator(
            task_id="check_rows", python_callable=_check
        )
        load = EmptyOperator(task_id="load")
        alert_empty = EmptyOperator(task_id="alert_empty")
        publish = EmptyOperator(
            task_id="publish",
            # One branch leg is always skipped; all_success would
            # skip publish on every path, one_success would publish
            # after a failed load. This rule is the exact fit.
            trigger_rule="none_failed_min_one_success",
        )
        extract >> check_rows >> [load, alert_empty] >> publish
    return dag


def main():
    assert choose_path(1200) == "load"
    assert choose_path(1) == "load"
    assert choose_path(0) == "alert_empty"
    try:
        choose_path(-1)
    except ValueError:
        pass
    else:
        raise AssertionError("negative row_count must raise, not branch")
    print("choose_path: 1200 -> load, 0 -> alert_empty, -1 -> ValueError")
    print("All assertions passed.")


if __name__ == "__main__":
    main()
