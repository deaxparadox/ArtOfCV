# 8.4 Design the index around the questions people ask

Alder’s support screen fetches the latest dispatch policies for one site. The audit team asks a different question: “What did the handbook say at the start of last quarter?” Both workflows involve time and policy, but they do different work. The support screen starts from a known depot and wants a small recent list. The audit screen starts from an effective instant and may inspect several revisions. An **access pattern** describes the fields a query filters, the order it requests, and how many records it needs.

## 8.4 Turn real questions into predicates

| Question | Fields and operation |
| --- | --- |
| Which policies can this dispatcher search for Depot A? | Authorized tenant and groups, depot equality, effective interval containing the requested instant. |
| What was recently published for this depot? | Tenant, depot, and allowed group, then sort by publication time and take the first few. |
| Where did this answer come from? | Exact chunk identity, then the versioned lineage join from [Section 8.2](QA-8.2-chunk-lineage.md). |
| Which records must be removed after a document deletion? | Tenant plus document ID, spanning every indexed chunk the policy requires deleting. |

A **predicate** is a condition a row must satisfy. A generated classification such as “likely about Depot A” can help choose the query predicates, subject to application rules. Tenant and group predicates come from verified identity and access policy. Decide which filters are mandatory, which defaults the user can override, and which are optional preferences as in [Section 8.3](QA-8.3-filter-display-and-ranking-metadata.md).

## 8.4 Find one slice of an ordered index

For the latest-published screen, the fixture uses three equality predicates: tenant, depot, and group. A **multi-column index** puts the rows in order by the first column, breaks ties with the second, and continues in that way. With `(tenant, depot, read_group, published_day DESC, id)`, fixing the first three fields identifies a contiguous region. Inside that region the publish day already runs from newest to oldest. The ID breaks date ties, so a `LIMIT 2` has a well-defined order. If the query drops depot, the records for each depot occupy different parts of the index, each with its own date ordering. A single traversal of that ordering will not produce a tenant-wide date order.

An as-of query needs the effective start at or before the requested instant and the effective end after it, or an open end. One common plan narrows by the equality fields and a range on the start, then checks the end for the resulting candidates. A second inequality does not automatically provide a second independent seek inside the same ordered index. Measure with known-depot and all-depot queries, with common and rare authorization groups, and with realistic history lengths before choosing more index keys. Each extra index consumes storage and adds work on writes.

## 8.4 Inspect an actual query plan

In this Python 3.13 example, `published_day` is an illustrative integer day number. The query asks for Alder, Depot A, and the dispatch group. The restricted and Birch rows carry newer day values but are outside that equality slice. From the remaining rows, days 12 and 9 win. The `WHERE` clause expresses authorization for the fixture’s single-group model. The index accelerates finding the rows but cannot supply a group predicate that the caller forgot. A real service may need several group memberships or a join against grants.

Run the same SQL once with a table alone and once with the multi-column index. `EXPLAIN QUERY PLAN` reports which access path SQLite chose. The output records the plan and asserts that the ordered result is identical before and after adding the index. The wording of a plan can vary with the SQLite version. This tiny dataset shows the plan change and supplies no latency estimate.

Run [`ch8_4_designing_for_access_patterns.py`](code/ch8_4_designing_for_access_patterns.py) from `docs/RAG/code` with `.venv/bin/python -B ch8_4_designing_for_access_patterns.py`.

```python
import sqlite3
from contextlib import closing


query = """
    SELECT id, published_day
    FROM policy
    WHERE tenant = ? AND depot = ? AND read_group = ?
    ORDER BY published_day DESC, id
    LIMIT 2
"""
scope = ("alder", "depot-a", "dispatch")

with closing(sqlite3.connect(":memory:")) as db:
    db.execute("""
        CREATE TABLE policy (
            id TEXT NOT NULL PRIMARY KEY, tenant TEXT NOT NULL,
            depot TEXT NOT NULL, read_group TEXT NOT NULL,
            published_day INTEGER NOT NULL
        )
    """)
    db.executemany("INSERT INTO policy VALUES (?, ?, ?, ?, ?)", [
        ("a-old", "alder", "depot-a", "dispatch", 5),
        ("a-note", "alder", "depot-a", "dispatch", 9),
        ("a-r2", "alder", "depot-a", "dispatch", 12),
        ("a-brief", "alder", "depot-a", "supervisors", 13),
        ("b-policy", "birch", "depot-a", "dispatch", 14),
        ("other-depot", "alder", "depot-b", "dispatch", 15),
    ])

    print("SQLite", sqlite3.sqlite_version)
    print("Without the composite index:")
    for _, _, _, detail in db.execute("EXPLAIN QUERY PLAN " + query, scope):
        print(detail)
    before = db.execute(query, scope).fetchall()

    db.execute("""
        CREATE INDEX recent_policy
        ON policy (tenant, depot, read_group, published_day DESC, id)
    """)
    print("With the composite index:")
    for _, _, _, detail in db.execute("EXPLAIN QUERY PLAN " + query, scope):
        print(detail)
    after = db.execute(query, scope).fetchall()

    assert before == after == [("a-r2", 12), ("a-note", 9)]
    print(after)
```

```text
SQLite 3.45.1
Without the composite index:
SCAN policy
USE TEMP B-TREE FOR ORDER BY
With the composite index:
SEARCH policy USING COVERING INDEX recent_policy (tenant=? AND depot=? AND read_group=?)
[('a-r2', 12), ('a-note', 9)]
```

On the recorded run, the first plan scans the table and uses a temporary structure to sort. The second uses a **covering index**, meaning all columns the query needs are available from that index. The equality fields guide the search and the next fields provide the requested order. The plan has no separate sort step.

## Try it yourself

Suppose a tenant-wide audit runs the same query without depot or group constraints and sorts by publication day. Would the same index provide the requested order? What would you test before changing it?

**Solution.** Within one tenant, its day order restarts for each depot and group combination. Test a plan whose leading columns reflect the audit’s actual mandatory equality predicates, with publication day and a tie-breaker after them. Keep authorization in the audit query, even if it requires a separate join. Compare plan and workload results before paying for another index.

The same document can occupy several rows and several indexes. [Section 8.5](QA-8.5-updates-and-deletes.md) follows those rows when Alder publishes a new revision and later removes it.

## Sources

- [Query Planning](https://www.sqlite.org/queryplanner.html#multicolumn), SQLite. Explains multi-column indexes, covering indexes, and satisfying a sort with index order.
- [EXPLAIN QUERY PLAN](https://www.sqlite.org/eqp.html), SQLite. Describes scan and search output and the temporary sorting indicator.
- [The SQLite Query Optimizer Overview: WHERE Clause Analysis](https://www.sqlite.org/optoverview.html#where_clause_analysis), SQLite. Describes equality prefixes and indexed range conditions.

Verified on: 2026-12-17
