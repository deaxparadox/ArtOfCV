import sqlite3
from contextlib import closing


def apply(
    db: sqlite3.Connection, doc: str, seq: int, bodies: list[str] | None
) -> bool:
    with db:
        accepted = db.execute("""
            INSERT INTO heads VALUES (?, ?, ?)
            ON CONFLICT (doc) DO UPDATE SET
                seq = excluded.seq, deleted = excluded.deleted
            WHERE excluded.seq > heads.seq
            RETURNING seq
        """, (doc, seq, bodies is None)).fetchall()
        if not accepted:
            return False

        db.execute("DELETE FROM chunks WHERE doc = ?", (doc,))
        if bodies is not None:
            db.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?)", [
                (doc, seq, ordinal, body)
                for ordinal, body in enumerate(bodies)
            ])
        return True


def show(db: sqlite3.Connection, label: str) -> None:
    seq, deleted = db.execute(
        "SELECT seq, deleted FROM heads WHERE doc = ?", ("handbook",)
    ).fetchone()
    bodies = [body for (body,) in db.execute(
        "SELECT body FROM chunks WHERE doc = ? ORDER BY ordinal", ("handbook",)
    )]
    print(f"{label}: seq={seq}, deleted={bool(deleted)}, chunks={bodies}")


with closing(sqlite3.connect(":memory:", autocommit=False)) as db:
    db.executescript("""
        CREATE TABLE heads (
            doc TEXT NOT NULL PRIMARY KEY,
            seq INTEGER NOT NULL,
            deleted INTEGER NOT NULL
        );
        CREATE TABLE chunks (
            doc TEXT NOT NULL, seq INTEGER NOT NULL, ordinal INTEGER NOT NULL,
            body TEXT NOT NULL CHECK (length(body) > 0),
            PRIMARY KEY (doc, seq, ordinal)
        );
    """)
    db.commit()

    r1 = ["Weekdays: 16:00", "Holidays: 13:00"]
    r2 = ["Weekdays: 15:30. Holidays: 13:00"]
    initial = apply(db, "handbook", 1, r1)
    assert initial
    show(db, "Initial publish")
    replacement = apply(db, "handbook", 2, r2)
    assert replacement
    show(db, "Replacement")

    try:
        apply(db, "handbook", 3, ["First chunk", ""])
    except sqlite3.IntegrityError:
        assert db.execute("SELECT seq FROM heads").fetchall() == [(2,)]
        assert db.execute("SELECT body FROM chunks").fetchall() == [(r2[0],)]
        show(db, "After failed replacement")
    else:
        raise AssertionError("The empty chunk was accepted.")

    deleted = apply(db, "handbook", 3, None)
    stale_update = apply(db, "handbook", 2, r2)
    duplicate_delete = apply(db, "handbook", 3, None)
    assert deleted and not stale_update and not duplicate_delete
    assert db.execute("SELECT seq, deleted FROM heads").fetchall() == [(3, 1)]
    assert db.execute("SELECT * FROM chunks").fetchall() == []
    show(db, "After deletion and replays")
