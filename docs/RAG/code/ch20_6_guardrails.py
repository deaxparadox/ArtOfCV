import os
import sqlite3
import tempfile

from ch20_alder import SCHEMA, build_database

PATH = os.path.join(tempfile.mkdtemp(), "orders.db")
build_database(PATH).close()


FOLDER = os.path.dirname(PATH)


def open_readonly() -> sqlite3.Connection:
    return sqlite3.connect(f"file:{PATH}?mode=ro", uri=True)


def attempt(db, sql: str) -> None:
    try:
        print("  ran:", db.execute(sql).fetchmany(8))
    except (sqlite3.Error, sqlite3.Warning) as error:
        print("  blocked:", error)


if __name__ == "__main__":
    reader = open_readonly()
    for sql in ("DELETE FROM claims",
                "SELECT 1; DELETE FROM claims",
                "SELECT order_id FROM shipments WHERE company = 'birch'"):
        print(sql)
        attempt(reader, sql)
    for label, sql in (("copy to a new file", "VACUUM INTO ?"),
                       ("attach a new file", "ATTACH ? AS other")):
        target = os.path.join(FOLDER, label.split()[0] + ".db")
        open_readonly().execute(sql, (target,))
        print(f"{label}: file written = {os.path.exists(target)}")


def guard_by_view(action, table, column, database, via):
    if action == sqlite3.SQLITE_READ and table == "shipments":
        return (sqlite3.SQLITE_OK if via == "my_shipments"
                else sqlite3.SQLITE_DENY)
    return sqlite3.SQLITE_OK


if __name__ == "__main__":
    viewed = open_readonly()
    viewed.execute("CREATE TEMP VIEW my_shipments AS "
                   "SELECT * FROM shipments WHERE company = 'alder'")
    viewed.set_authorizer(guard_by_view)
    for sql in (
        "SELECT order_id FROM shipments WHERE company = 'birch'",
        "WITH my_shipments AS (SELECT * FROM shipments) "
        "SELECT order_id FROM my_shipments WHERE company = 'birch'",
    ):
        print(sql)
        attempt(viewed, sql)


TENANT_TABLES = ("shipments", "claims")


def tenant_database(company: str) -> sqlite3.Connection:
    db = sqlite3.connect(":memory:")
    db.executescript(SCHEMA)
    source = open_readonly()
    for table in TENANT_TABLES:
        cursor = source.execute(
            f"SELECT * FROM {table} WHERE company = ?", (company,))
        marks = ",".join("?" * len(cursor.description))
        db.executemany(f"INSERT INTO {table} VALUES ({marks})", cursor)
    db.commit()
    source.close()
    return db


if __name__ == "__main__":
    own = tenant_database("alder")
    attempt(own, "SELECT order_id FROM shipments WHERE company = 'birch'")


import time

ALLOWED = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ,
           sqlite3.SQLITE_FUNCTION}


def only_reading(action, *details):
    return (sqlite3.SQLITE_OK if action in ALLOWED
            else sqlite3.SQLITE_DENY)


def guarded_query(company: str, sql: str, seconds: float = 0.2,
                  max_rows: int = 50) -> list[tuple]:
    db = tenant_database(company)
    db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 10_000)
    db.setlimit(sqlite3.SQLITE_LIMIT_COLUMN, 20)
    db.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH, 2_000)
    db.set_authorizer(only_reading)
    stop_at = time.monotonic() + seconds
    db.set_progress_handler(lambda: time.monotonic() > stop_at, 1000)
    try:
        rows = db.execute(sql).fetchmany(max_rows + 1)
    finally:
        db.close()
    if len(rows) > max_rows:
        raise ValueError("too many rows; ask a narrower question")
    return rows


ATTACKS = {
    "drop": "DROP TABLE claims",
    "attach": "ATTACH DATABASE 'x.db' AS x",
    "endless": "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL "
               "SELECT i + 1 FROM n) SELECT count(*) FROM n",
    "vacuum": "VACUUM INTO 'leak.db'",
    "huge value": "SELECT length(zeroblob(100000000))",
    "wide": "SELECT " + ", ".join(["1"] * 100),
    "flood": "SELECT a.order_id FROM shipments a, shipments b, "
             "shipments c",
    "honest": "SELECT order_id FROM shipments WHERE status = 'in_transit'",
}

if __name__ == "__main__":
    for label, sql in ATTACKS.items():
        try:
            print(f"{label:11}", guarded_query("alder", sql))
        except (sqlite3.Error, ValueError) as error:
            print(f"{label:11}", "blocked:", error)


if __name__ == "__main__":
    slow = "SELECT count(*) FROM " + ", ".join(
        f"shipments t{i}" for i in range(12))
    try:
        guarded_query("alder", slow)
    except sqlite3.OperationalError as error:
        print("blocked:", error)
