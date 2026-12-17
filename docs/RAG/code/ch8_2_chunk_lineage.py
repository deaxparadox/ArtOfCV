import sqlite3
from contextlib import closing


with closing(sqlite3.connect(":memory:")) as db:
    db.execute("PRAGMA foreign_keys = ON")
    db.executescript("""
        CREATE TABLE revision (
            doc TEXT NOT NULL, rev TEXT NOT NULL, archive TEXT NOT NULL,
            PRIMARY KEY (doc, rev)
        );
        CREATE TABLE section (
            doc TEXT NOT NULL, rev TEXT NOT NULL, sec TEXT NOT NULL,
            page INTEGER NOT NULL CHECK (page >= 1),
            PRIMARY KEY (doc, rev, sec),
            FOREIGN KEY (doc, rev) REFERENCES revision (doc, rev)
        );
        CREATE TABLE chunk (
            id TEXT NOT NULL PRIMARY KEY,
            doc TEXT NOT NULL, rev TEXT NOT NULL, sec TEXT NOT NULL,
            body TEXT NOT NULL,
            FOREIGN KEY (doc, rev, sec) REFERENCES section (doc, rev, sec)
        );
    """)
    db.executemany("INSERT INTO revision VALUES (?, ?, ?)", [
        ("handbook", "r1", "archive/r1.pdf"),
        ("handbook", "r2", "archive/r2.pdf"),
    ])
    db.executemany("INSERT INTO section VALUES (?, ?, ?, ?)", [
        ("handbook", "r1", "weekday", 2),
        ("handbook", "r2", "weekday", 4),
    ])
    db.execute("INSERT INTO chunk VALUES (?, ?, ?, ?, ?)", (
        "c-a2", "handbook", "r2", "weekday", "Weekday orders close at 15:30.",
    ))

    citation = db.execute("""
        SELECT c.body, r.archive, s.page
        FROM chunk AS c
        JOIN section AS s USING (doc, rev, sec)
        JOIN revision AS r USING (doc, rev)
        WHERE c.id = ?
    """, ("c-a2",)).fetchall()
    assert citation == [
        ("Weekday orders close at 15:30.", "archive/r2.pdf", 4)
    ]
    body, archive, page = citation[0]
    print(body)
    print(f"Citation: {archive}, page {page}")

    try:
        db.execute("INSERT INTO chunk VALUES (?, ?, ?, ?, ?)", (
            "c-a3", "handbook", "r3", "weekday", body,
        ))
    except sqlite3.IntegrityError:
        print("Missing parent revision rejected.")
    else:
        raise AssertionError("A chunk with no parent was accepted.")
