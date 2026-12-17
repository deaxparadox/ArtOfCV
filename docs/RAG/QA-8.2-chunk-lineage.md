# 8.2 Follow a search hit back to its source

A dispatcher opens the citation attached to “Weekday orders close at 15:30.” It points to the right handbook, but the link resolves to its latest copy. By then the handbook has changed again. The person reading the answer needs to find the words the system actually used.

**Lineage** records how a search artifact was derived. Give the logical document a stable ID as in [Section 6.5](QA-6.5-document-identity-and-versioning.md). Under that document, identify the revision whose source was parsed. A section belongs to that revision, and the chunk belongs to the section. A chunk’s page number or offsets can then be interpreted against the appropriate source. If its offsets refer to cleaned text, a link into the original PDF also requires a mapping from cleaned coordinates to source locations.

```text
chunk c-a2
  -> section weekday, revision r2, document handbook
  -> document handbook at r2
  -> archived source handle, then page 4
```

In Alder’s fixture the old and new revisions both have a section named `weekday`. Linking on section name alone is ambiguous. Even combining document ID and section ID can attach r2’s chunk to r1’s heading. The lookup needs the revision as well.

## 8.2 Make an ambiguous link fail during ingestion

A **primary key** identifies a row. A **foreign key** requires values on a child row to match a key on its parent. A key made of several columns is called a **composite key**. Give `revision` the key `(doc, rev)`, and give `section` the key `(doc, rev, sec)`. In this single-tenant fixture, `doc` is the stable document ID and each revision row also holds an archive reference. In a shared database, include tenant scope in these keys and joins if document identity is only unique within a tenant.

The chunk comes in with `("handbook", "r2", "weekday")`. SQLite looks for that whole tuple in `section`. The citation query walks the same relationship in reverse order from insertion: find the chunk by ID, join to its section using all three columns, then join to the revision using `doc` and `rev`. The resulting page and archive handle refer to the same revision. The example uses a section-level page because the section fits on one page. For a section spanning several pages, record the chunk’s narrower location as well.

Run with Python 3.13 and its standard-library `sqlite3` module. The `:memory:` database disappears when the connection closes. Enable foreign keys before inserting rows. The question marks in `execute` are value placeholders, with the corresponding values passed separately. The script inserts both real revisions and deliberately tries to attach a chunk to a nonexistent r3. A production citation endpoint must also check whether the caller can open the archived source.

Run [`ch8_2_chunk_lineage.py`](code/ch8_2_chunk_lineage.py) from `docs/RAG/code` with `.venv/bin/python -B ch8_2_chunk_lineage.py`.

```python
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
```

```text
Weekday orders close at 15:30.
Citation: archive/r2.pdf, page 4
Missing parent revision rejected.
```

The foreign key checks that the parent exists. It cannot tell whether an extractor copied the right text from page 4. If a process points at a real section of the wrong revision, the database may accept it. Pair structural checks here with [Section 7.8’s source-slice check](QA-7.8-chunking-mistakes-and-checks.md) and retain the extractor version when coordinates may change between runs.

## Try it yourself

Suppose both revisions have a `weekday` section and the citation query drops `rev` from the join between chunk and section. What might its result look like?

**Solution.** The single chunk can match both section rows. Its 15:30 text could appear with the r1 heading or page as well as with the correct r2 citation. A uniqueness guarantee on the full parent key only helps a join that uses the full key.

Once a hit can be cited, we can examine the fields that determine whether it should become a hit in the first place. [Section 8.3](QA-8.3-filter-display-and-ranking-metadata.md) follows one query through those decisions.

## Sources

- [SQLite Foreign Key Support](https://www.sqlite.org/foreignkeys.html), SQLite. Documents per-connection enforcement and composite keys.
- [sqlite3](https://docs.python.org/3.13/library/sqlite3.html), Python 3.13. Documents in-memory connections, bound parameters, and integrity errors.

Verified on: 2026-12-17
