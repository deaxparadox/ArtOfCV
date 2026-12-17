# 8.5 Replace and delete chunks without resurrecting old policy

Alder’s first published handbook yields two searchable chunks, for weekdays and holidays. A revision keeps both rules together in one section. The ingestion worker writes the new chunk with the 15:30 weekday cutoff. A search still finds the old holiday chunk. Even if every write succeeded, replacing just the chunks that arrived left a row that no longer belongs to the source.

## 8.5 Give a chunk identity within a revision and a build

The document ID follows the handbook through revisions. The chunk ID can include scope, document, revision, section, chunk boundaries, and the version of the parser and chunking recipe that produced those boundaries. An ordinal, meaning an item’s position in a sequence, is a convenient stand-in for section and boundaries when the build is deterministic. A retry of the same build can then address the same IDs. A change to chunking can reuse an ordinal for different text, so it needs a new build identity. A body hash alone collapses identical words from different pages or different authorization scopes. Preserve each occurrence’s provenance even if you share its computed embedding, the numeric representation used for similarity search.

One way to publish a revision is to replace the entire active chunk set for the document. In the running system Alder may need prior revisions for authorized historical queries, with their effective intervals intact. The fixture keeps only live search rows and treats archival as a separate concern. It begins after the new rule’s effective time, so event ordering determines which build is published. A future-effective revision needs a scheduled activation or an applicability check in search.

## 8.5 Remember a deletion even after the chunks are gone

In [Section 6.2](QA-6.2-connectors-and-sync.md) a connector checkpoint makes synchronization replayable. Here, the event feed also provides a monotonically increasing per-document sequence, meaning each newer event has a larger number. If the worker deletes everything about the handbook at sequence 3, a retried event 2 can bring the whole document back. Keep a **tombstone**, a searchable-state record that marks the document deleted and remembers sequence 3. A retry at sequence 2 can now be rejected. The fixture assumes retries at one sequence are identical. If the real feed can send conflicting payloads for the same sequence, detect that inconsistency rather than treating both as legitimate.

```text
event 1 -> active heads: 1 -> two live chunks
event 2 -> active heads: 2 -> one live chunk
event 3 -> deleted head: 3 -> no live chunks
event 2 -> rejected        -> still no live chunks
```

Here the head is the latest applied state for one document. `ON CONFLICT` changes the head only when the incoming sequence is higher. SQLite calls this insert-or-update operation an **upsert**. In the SQL, `excluded.seq` is the incoming value and `heads.seq` is the stored value. `RETURNING` provides one row when a head was written and zero when an old event was ignored. Only the accepted event may clear the previous set. An update supplies a list of new bodies, while `None` denotes a deletion. A transaction groups all the accepted writes into one change that either commits or rolls back.

## 8.5 Observe an incomplete replacement rolling back

The Python 3.13 fixture uses SQLite 3.45.1 through `sqlite3`. The test intentionally makes an event 3 replacement fail after it updates the head, deletes the old rows, and starts inserting the new set. Its second body is the empty string and violates the schema’s check. Leaving the `with db:` block on that exception rolls back the transaction, so the head returns to sequence 2 and the 15:30 text remains. Then a valid deletion at sequence 3 succeeds. The final replay tries both event 2 and a duplicate event 3. Neither changes the state.

Run [`ch8_5_updates_and_deletes.py`](code/ch8_5_updates_and_deletes.py) from `docs/RAG/code` with `.venv/bin/python -B ch8_5_updates_and_deletes.py`.

```python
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
```

```text
Initial publish: seq=1, deleted=False, chunks=['Weekdays: 16:00', 'Holidays: 13:00']
Replacement: seq=2, deleted=False, chunks=['Weekdays: 15:30. Holidays: 13:00']
After failed replacement: seq=2, deleted=False, chunks=['Weekdays: 15:30. Holidays: 13:00']
After deletion and replays: seq=3, deleted=True, chunks=[]
```

## 8.5 Publish coherently across multiple services

A SQLite transaction covers the local tables in the example. If lexical and vector indexes live in different services, each may acknowledge and expose updates at a different time. Stage both copies together under a new build ID and verify they are queryable before switching a durable publication record to that build. Each request should hold one build decision throughout retrieval and citation lookup. During rollback, retain the current denial and deletion checks so moving a search pointer cannot restore withdrawn content. Use idempotent index writes, durable retry state, and cleanup after references to the old build have drained.

Keep the tombstone for as long as old events, caches, or restores can reintroduce the document. Apply a deletion or revocation to the serving gate promptly and propagate it through indexes and cached evidence. Removing records from live search and physically purging authorized archives and backups can have different lifecycles. Track completion at each copy governed by the removal policy.

## Try it yourself

A worker crashes after writing the first chunk of a new build to a remote vector index. What should a request see, and where does the worker resume?

**Solution.** Before publication, requests should still use the complete previous build, subject to current deletion and access rules. Retry the target build under the same identities, write or verify the complete desired set and its readiness, and switch the publication record only after both retrieval paths are ready.

That publication record also needs to identify which physical targets it controls. [Section 8.6](QA-8.6-namespaces-collections-and-multi-index-layouts.md) chooses those targets for Alder’s tenants and workloads.

## Sources

- [Transaction](https://www.sqlite.org/lang_transaction.html), SQLite. Describes commit, rollback, and write transaction behavior.
- [UPSERT](https://www.sqlite.org/lang_upsert.html) and [RETURNING](https://www.sqlite.org/lang_returning.html), SQLite. Explain the conflict condition and how to return a row for each directly modified row.
- [sqlite3: How to use the connection context manager](https://docs.python.org/3.13/library/sqlite3.html#how-to-use-the-connection-context-manager), Python 3.13. Explains commit and rollback on leaving the block.
- [Check data freshness](https://docs.pinecone.io/guides/data/check-data-freshness), Pinecone. Documents how acknowledged writes and query visibility can differ in its service.

Verified on: 2026-12-17
