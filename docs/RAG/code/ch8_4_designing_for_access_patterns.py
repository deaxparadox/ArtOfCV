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
