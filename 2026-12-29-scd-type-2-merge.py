"""Day 38 — SCD Type 2: keep history, not just the latest value.

Problem
-------
A customer dimension is loaded daily from a CRM snapshot. A plain
upsert (MERGE on customer_id, update when matched) answers "where
does this customer live now?" but destroys "where did they live when
they placed that March order?" — every historical fact row joined to
the dimension silently picks up today's city, and last quarter's
revenue-by-city report changes retroactively.

Lesson
------
Slowly Changing Dimension Type 2 keeps one row per *version* of the
entity, with an effective window and a current flag:

    customer_id | city      | effective_from | effective_to | is_current
    C001        | Hyderabad | 2026-01-01     | 2026-03-15   | false
    C001        | Pune      | 2026-03-15     | NULL         | true

The daily load is a two-step merge, and the order matters:

1. CLOSE changed current rows: where the snapshot's tracked
   attributes differ from the current dimension row, set
   effective_to = today, is_current = false. Unchanged rows are
   left completely alone — closing and reopening them would mint a
   new version every day and bloat the dimension.
2. INSERT new versions for changed and brand-new keys with
   effective_from = today, effective_to = NULL, is_current = true.

In Delta/PySpark that is two MERGEs (or one MERGE with a staged
"merge key" trick): first
``whenMatchedUpdate(condition="target.is_current AND
source.city <> target.city", set={"effective_to": ..., ...})``,
then an anti-join insert of snapshot rows with no current match.
The change comparison must be NULL-safe (``<=>`` / eqNullSafe):
``source.city <> target.city`` is NULL, not true, when either side
is NULL, so a city going NULL -> 'Pune' would never close the old
row and the customer would end up with two current rows.

Facts then join on the window, not just the key:
``fact.customer_id = dim.customer_id AND fact.order_date >=
dim.effective_from AND (dim.effective_to IS NULL OR
fact.order_date < dim.effective_to)`` — half-open windows, so the
change day itself belongs to exactly one version.

This file mirrors the two-step load in pure Python.
"""

# Dimension as loaded on 2026-01-01.
DIM = [
    {"customer_id": "C001", "city": "Hyderabad",
     "effective_from": "2026-01-01", "effective_to": None,
     "is_current": True},
    {"customer_id": "C002", "city": "Mumbai",
     "effective_from": "2026-01-01", "effective_to": None,
     "is_current": True},
]

# CRM snapshot on 2026-03-15: C001 moved, C002 unchanged, C003 new.
SNAPSHOT = [
    {"customer_id": "C001", "city": "Pune"},
    {"customer_id": "C002", "city": "Mumbai"},
    {"customer_id": "C003", "city": "Chennai"},
]
LOAD_DATE = "2026-03-15"


def load_scd2(dim: list, snapshot: list, load_date: str) -> list:
    """One daily SCD2 load: close changed current rows, insert new."""
    dim = [dict(row) for row in dim]
    current = {r["customer_id"]: r for r in dim if r["is_current"]}

    # Step 1: close current rows whose tracked attributes changed.
    # Python != is NULL-safe here (None != "Pune" is True), which is
    # exactly what SQL needs <=> for.
    changed = []
    for snap in snapshot:
        cur = current.get(snap["customer_id"])
        if cur is not None and cur["city"] != snap["city"]:
            cur["effective_to"] = load_date
            cur["is_current"] = False
            changed.append(snap)

    # Step 2: insert a new current version for changed + new keys.
    # Unchanged keys get nothing — no daily version churn.
    still_current = {r["customer_id"] for r in dim if r["is_current"]}
    for snap in snapshot:
        if snap["customer_id"] not in still_current:
            dim.append({"customer_id": snap["customer_id"],
                        "city": snap["city"],
                        "effective_from": load_date,
                        "effective_to": None,
                        "is_current": True})
    return dim


def city_on(dim: list, customer_id: str, day: str):
    """Point-in-time lookup: the version whose window contains day."""
    for row in dim:
        if (row["customer_id"] == customer_id
                and row["effective_from"] <= day
                and (row["effective_to"] is None
                     or day < row["effective_to"])):
            return row["city"]
    return None


if __name__ == "__main__":
    dim = load_scd2(DIM, SNAPSHOT, LOAD_DATE)
    for row in dim:
        print(row)

    # C001 has two versions; the March order still sees Hyderabad,
    # an April order sees Pune, and the change day belongs to Pune.
    assert city_on(dim, "C001", "2026-03-01") == "Hyderabad"
    assert city_on(dim, "C001", "2026-03-15") == "Pune"
    assert city_on(dim, "C001", "2026-04-01") == "Pune"
    # C002 unchanged: still one row, no version churn.
    assert sum(r["customer_id"] == "C002" for r in dim) == 1
    # C003 inserted as current; exactly one current row per customer.
    assert city_on(dim, "C003", "2026-03-15") == "Chennai"
    for cid in ("C001", "C002", "C003"):
        assert sum(r["customer_id"] == cid and r["is_current"]
                   for r in dim) == 1

    # Re-running the same snapshot is a no-op (idempotent rerun).
    assert load_scd2(dim, SNAPSHOT, LOAD_DATE) == dim
    print("All assertions passed.")
