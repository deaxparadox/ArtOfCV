import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import closing
from dataclasses import dataclass


@dataclass(frozen=True)
class Change:
    sequence: int
    object_id: str
    body: str | None


def initialize(db: sqlite3.Connection) -> None:
    with db:
        db.execute("CREATE TABLE policies (object_id TEXT PRIMARY KEY, body TEXT NOT NULL)")
        db.execute("CREATE TABLE checkpoint (id INTEGER PRIMARY KEY, sequence INTEGER NOT NULL)")
        db.execute("INSERT INTO checkpoint VALUES (1, 0)")


def current_cursor(db: sqlite3.Connection) -> int:
    return db.execute("SELECT sequence FROM checkpoint WHERE id = 1").fetchone()[0]


def apply_page(db: sqlite3.Connection, changes: Iterable[Change]) -> None:
    with db:
        cursor = current_cursor(db)
        for event in changes:
            if event.sequence <= cursor:
                continue
            if event.sequence != cursor + 1:
                raise ValueError("Gap in the change feed")
            if event.body is None:
                db.execute("DELETE FROM policies WHERE object_id = ?", (event.object_id,))
            else:
                db.execute(
                    "INSERT INTO policies VALUES (?, ?) "
                    "ON CONFLICT(object_id) DO UPDATE SET body = excluded.body",
                    (event.object_id, event.body),
                )
            cursor = event.sequence
        db.execute("UPDATE checkpoint SET sequence = ? WHERE id = 1", (cursor,))


def interrupted(page: list[Change]) -> Iterator[Change]:
    yield page[0]
    raise RuntimeError("simulated interruption")


def state(db: sqlite3.Connection) -> tuple[int, dict[str, str]]:
    rows = db.execute("SELECT object_id, body FROM policies ORDER BY object_id")
    return current_cursor(db), dict(rows)


def main() -> None:
    with closing(sqlite3.connect(":memory:", autocommit=False)) as db:
        initialize(db)
        apply_page(db, [Change(1, "weekday", "16:00"), Change(2, "bulletin", "old")])
        before = state(db)
        page = [Change(3, "weekday", "15:30"), Change(4, "bulletin", None)]
        try:
            apply_page(db, interrupted(page))
        except RuntimeError as error:
            assert str(error) == "simulated interruption"
        else:
            raise AssertionError("The simulated interruption should have occurred")

        assert state(db) == before == (2, {"bulletin": "old", "weekday": "16:00"})
        print("After interruption:", state(db))
        apply_page(db, page)
        committed = state(db)
        assert committed == (4, {"weekday": "15:30"})
        print("After retry:", committed)
        apply_page(db, page)
        assert state(db) == committed
        print("After replay:", state(db))


if __name__ == "__main__":
    main()
