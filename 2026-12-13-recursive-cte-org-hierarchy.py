"""Day 25 — Org hierarchy with a recursive CTE: depth, chain, subtree size.

Problem
-------
An employees table stores only each person's direct manager
(emp_id, name, manager_id; the CEO's manager_id is NULL). The report
needs, per employee: their depth in the tree (CEO = 0), the full
management chain from the CEO down to them, and how many people are
in their subtree (their total reports, direct and indirect).

A self-join answers "who is my manager" and, joined again, "who is
my manager's manager" — but the tree's depth is not known in
advance, so no fixed number of joins covers every level.

Concept
-------
A recursive CTE walks the tree one level at a time until a level
adds no rows:

    WITH RECURSIVE tree AS (
        -- anchor: the root(s)
        SELECT emp_id, name, manager_id, 0 AS depth,
               name AS chain
        FROM employees WHERE manager_id IS NULL
        UNION ALL
        -- recursive step: children of the previous level
        SELECT e.emp_id, e.name, e.manager_id, t.depth + 1,
               concat(t.chain, ' > ', e.name)
        FROM employees e JOIN tree t ON e.manager_id = t.emp_id
    )
    SELECT ... FROM tree

Each iteration joins the table against *only the rows the previous
iteration produced*, so depth and the chain string accumulate as
the walk descends. Termination is data-driven: when a level finds
no children, the recursion stops — which is also the hazard. A
cycle in manager_id (A manages B manages A) never runs out of
children and recurses forever; production queries add a depth cap
(``WHERE t.depth < 20``) or a path-membership cycle check.

Subtree size needs no second recursion: once every row carries its
chain, a person's subtree is every chain that starts with their own
chain. That is a self-join on a prefix test — fine at report scale,
and it reuses the one walk instead of re-walking per manager.

Sample data (hand-checked)
--------------------------
Asha (CEO)
├── Ravi
│   ├── Meera
│   └── Kabir
└── Sana
    └── Dev
        └── Ira

depths:  Asha 0, Ravi/Sana 1, Meera/Kabir/Dev 2, Ira 3
subtree: Asha 7, Ravi 3, Sana 3, Dev 2, Meera/Kabir/Ira 1
Ira's chain: Asha > Sana > Dev > Ira

Run: python 2026-12-13-recursive-cte-org-hierarchy.py
     (needs a Spark session; Spark SQL supports WITH RECURSIVE)
"""
from pyspark.sql import SparkSession

EMPLOYEES = [
    (1, "Asha", None),
    (2, "Ravi", 1),
    (3, "Sana", 1),
    (4, "Meera", 2),
    (5, "Kabir", 2),
    (6, "Dev", 3),
    (7, "Ira", 6),
]

QUERY = """
WITH RECURSIVE tree AS (
    SELECT emp_id, name, manager_id, 0 AS depth, name AS chain
    FROM employees
    WHERE manager_id IS NULL
    UNION ALL
    SELECT e.emp_id, e.name, e.manager_id, t.depth + 1,
           concat(t.chain, ' > ', e.name)
    FROM employees e
    JOIN tree t ON e.manager_id = t.emp_id
    WHERE t.depth < 20          -- cycle guard: never walk forever
)
SELECT t.emp_id, t.name, t.depth, t.chain,
       count(s.emp_id) AS subtree_size
FROM tree t
JOIN tree s ON s.chain = t.chain
            OR s.chain LIKE concat(t.chain, ' > %')
GROUP BY t.emp_id, t.name, t.depth, t.chain
ORDER BY t.chain
"""


def main():
    spark = SparkSession.builder.master("local[*]").appName(
        "day25-recursive-cte-org-hierarchy").getOrCreate()
    spark.createDataFrame(
        EMPLOYEES, ["emp_id", "name", "manager_id"]
    ).createOrReplaceTempView("employees")

    result = spark.sql(QUERY)
    result.show(truncate=False)

    rows = {r["name"]: r for r in result.collect()}
    assert len(rows) == 7, f"every employee once, got {len(rows)}"
    assert rows["Asha"]["depth"] == 0
    assert rows["Ravi"]["depth"] == 1 and rows["Sana"]["depth"] == 1
    assert rows["Meera"]["depth"] == 2 and rows["Dev"]["depth"] == 2
    assert rows["Ira"]["depth"] == 3
    assert rows["Ira"]["chain"] == "Asha > Sana > Dev > Ira"
    # Subtree = own chain is a prefix of the descendant's chain.
    assert rows["Asha"]["subtree_size"] == 7
    assert rows["Ravi"]["subtree_size"] == 3
    assert rows["Sana"]["subtree_size"] == 3
    assert rows["Dev"]["subtree_size"] == 2
    assert rows["Meera"]["subtree_size"] == 1
    assert rows["Ira"]["subtree_size"] == 1

    print("OK: depths 0-3, Ira chain and subtree sizes 7/3/3/2/1")
    spark.stop()


if __name__ == "__main__":
    main()
