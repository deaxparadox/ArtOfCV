# 6.2 Connectors, crawlers, and incremental synchronization

Alder’s revised policy lands in the handbook at 09:00. The indexer runs at 09:10 and fetches the first page of updates. Its connection drops before the next page arrives. If it marks the whole synchronization complete, it can miss the new cutoff. If it starts again from the beginning every time, the team wastes its API allowance on pages it already processed. The connector needs to know what the source sent and what the destination has actually committed.

## Choose how to read the source

A **connector** is the integration that reads a particular source and maps its objects, changes, and metadata into the ingestion pipeline. Use the source’s API when it exposes stable IDs, pagination, permissions, and a reliable change feed. **Pagination** splits large result sets into several responses. Follow the continuation value supplied by the API rather than assuming the next request has a particular offset. Preserve credentials on the service, and apply the request deadlines and retry policy from [Section 2.3](QA-2.3-retries-timeouts-and-idempotency.md).

A **crawler** is a client that discovers and fetches pages, often starting from known URLs and following links. Alder might use one for an authorized carrier documentation site without a suitable API. Restrict the crawl to the intended scope, track visited pages, and cap the rate and depth. Follow applicable crawler rules such as the Robots Exclusion Protocol. Those rules express crawling preferences and do not grant access to restricted resources. An HTTP **entity tag** or **ETag** is a server-provided validator for a representation. Where the server supports it, a conditional request with `If-None-Match` can avoid downloading an unchanged body. That checks a particular resource and does not by itself list which links, pages, or permissions have changed.

## Separate a complete baseline from the changes after it

A **full sync** reads the complete authorized collection in a defined scope. It is useful for building the first index, verifying a drifted replica, or recovering when an incremental cursor expires. A disappearing record can be treated as a removal only after the connector has obtained a complete view and understood what disappearance means. If an archive page failed to load or a service credential lost access, a partial inventory can look deceptively like many deletes. Stage the replacement or reconcile only after verifying completeness. When a source offers a snapshot together with a starting cursor, use that consistent cut so edits during the scan are neither missed nor applied against the wrong baseline.

An **incremental sync** reads what changed since a saved **cursor**, the source-specific value that marks progress. It can be an opaque token the client stores and returns unmodified. A **change feed** can report new objects, edits, deletes, or permission changes. An explicit delete message is often called a **tombstone**. Apply removals to the document and its derived search entries. If the only available filter is an update timestamp, check how ties, clock precision, delayed events, and deletions are represented. One safe pattern for some sources is a stable ordering by timestamp and object ID, an overlapping scan, and idempotent writes. Use it only when the API’s ordering and deletion guarantees make it valid. Periodic full reconciliation can catch gaps the incremental mechanism cannot report.

## Commit each page and its cursor together

In this Python 3.13 example, SQLite keeps a copy of the policies and the last processed sequence number. Changes 1 and 2 create the weekday policy at 16:00 and an old bulletin. Change 3 replaces the policy with the 15:30 version, and change 4 removes the old bulletin. The fixture uses one writer and a contiguous ordered feed. This sequence check is specific to the fixture. A production adapter would follow the source’s protocol, including its handling of opaque continuation tokens or changes arriving out of order.

An **upsert** inserts a row for a new object ID or updates fields for an existing ID. The loop skips sequence numbers already committed. It checks that the next one is exactly one ahead, applies the upsert or delete, and advances the cursor variable. The final database update and all row changes occur in one **transaction**, a set of operations that commit together or roll back together. The failed page raises after delivering change 3. The row goes back to 16:00 and the cursor stays at 2. When the page is retried, 3 and 4 are both applied. Replaying the page again is harmless.

Run [`ch6_2_connectors_and_sync.py`](code/ch6_2_connectors_and_sync.py) from `docs/RAG/code` with `.venv/bin/python -B ch6_2_connectors_and_sync.py`.

```python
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
```

```text
After interruption: (2, {'bulletin': 'old', 'weekday': '16:00'})
After retry: (4, {'weekday': '15:30'})
After replay: (4, {'weekday': '15:30'})
```

Both rows and checkpoint are in the same SQLite database so the transaction can cover them. If your target index is a separate service, avoid assuming that saving a local cursor also commits remote writes. Stage changes durably, make remote application idempotent using versioned IDs or the destination’s documented mechanisms, and advance the checkpoint only when the coverage of the applied changes is known. Test recovery after a partial write and a lost acknowledgment, in addition to the happy path.

## Try it yourself

The connector writes the 15:30 policy, saves cursor 4, then fails before deleting the bulletin from change 4. On restart, it asks for changes after cursor 4. What survives and how can Alder prevent the inconsistency?

**Solution.** The policy is new but the retired bulletin may remain searchable because the connector will never request its delete again. Store the cursor with the applied changes where a transaction can cover both, or use a durable change record and idempotent remote application before declaring the page complete. The cursor records committed progress, not merely received data.

A successful sync brings the bytes to Alder. [Section 6.3](QA-6.3-document-parsing.md) checks whether those bytes still contain the policy in a form retrieval can use.

## Sources

- [Use delta query to track changes in Microsoft Graph data](https://learn.microsoft.com/en-us/graph/delta-query-overview), Microsoft Learn. Documents paginated delta responses, opaque state tokens, removals, and reset conditions.
- [RFC 9110: HTTP Semantics](https://www.rfc-editor.org/rfc/rfc9110.html#section-13), June 2022. Defines conditional requests and entity-tag validators.
- [RFC 9309: Robots Exclusion Protocol](https://www.rfc-editor.org/rfc/rfc9309.html), September 2022. Specifies crawler directives and their relationship to access control.
- [Python 3.13: sqlite3 transaction control](https://docs.python.org/3.13/library/sqlite3.html#transaction-control). Documents transaction behavior and connection context management.

Verified on: 2026-12-17
