import sqlite3

from ch21_3_building import TRIPLES

db = sqlite3.connect(":memory:")
db.execute("CREATE TABLE edge (head TEXT, rel TEXT, tail TEXT, note TEXT)")
db.executemany("INSERT INTO edge VALUES (?,?,?,?)", TRIPLES)

WALK = """
WITH RECURSIVE walk(node, depth, route) AS (
    SELECT :start, 0, :start
  UNION ALL
    SELECT e.tail, w.depth + 1, w.route || ' > ' || e.tail
    FROM walk w JOIN edge e ON e.head = w.node
    WHERE w.depth < :limit AND instr(w.route, e.tail) = 0
)
SELECT depth, route FROM walk WHERE depth > 0 ORDER BY depth, route"""

if __name__ == "__main__":
    for row in db.execute(WALK, {"start": "Order 1003", "limit": 4}):
        print(*row)
