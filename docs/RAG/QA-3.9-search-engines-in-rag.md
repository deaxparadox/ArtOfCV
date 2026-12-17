# 3.9 Put a keyword search engine behind a RAG service

Alder now has a scorer small enough to explain on a whiteboard. The support team needs to use it on a changing handbook without rebuilding a Python dictionary in every process. It already stores policy metadata and can add a full-text index that returns candidate passages to the model. The model can answer from normal search results. A vector store can wait until the team encounters questions this baseline cannot answer reliably.

## Separate indexing from the question path

A **search engine** maintains indexes and exposes operations for retrieving and ranking documents. SQLite's FTS5 extension adds full-text search inside a database. Elasticsearch offers a search service with text analyzers, structured fields, and index refresh behavior. Apache Solr is another search server built on the Lucene search library. Each can supply a **retriever** for retrieval-augmented generation, or RAG. The integration's useful contract is that it returns the appropriate excerpts with identifiers and provenance. It does not need to know how the model will phrase the answer.

```text
indexing: policy text + metadata -> searchable collection

question: validated scope + search text
                      |
                      v
          filtered and ranked passages
                      |
                      v
          passage IDs + text -> model -> cited answer
```

At indexing time, keep stable source IDs, version or effective dates, and access metadata beside the indexed text. The version helps distinguish `A-2025` from `A-2026` even when their search terms match. At query time, interpret the question, apply the user's scope, retrieve a shortlist, and send only eligible excerpts into the budgeted prompt. Keep IDs in the prompt and check the returned citations as in [Section 2.5](QA-2.5-validating-model-outputs.md). If the model receives no applicable evidence, say that the system cannot confirm the answer. If search produced good evidence and the answer still misstates it, investigate generation separately.

## Run FTS5 with authorization and freshness conditions

The example runs in Python 3.13 against an in-memory SQLite database with FTS5 enabled. It was executed with SQLite 3.45.1. Python's `sqlite3` module uses the SQLite library available in the running interpreter. If creating an FTS5 table reports that the module is missing, use a Python build linked with an FTS5-enabled SQLite library. The example imports the corpus, analyzer, and error-code fixture from [Sections 3.1](QA-3.1-retrieval-problem.md), [3.2](QA-3.2-tokenization-and-normalization.md), and [3.8](QA-3.8-lexical-strengths-and-blind-spots.md).

`documents` holds the current flag, the access group, and the original excerpt. `handbook` is a **virtual table**, a table whose operations are implemented by the FTS5 module. Rows use the same SQLite `rowid` on both sides so the query can join a lexical match to its metadata. The fixture builds both in one transaction after creating the schema. A production ingestion job should maintain linkage for edits and deletes too, and verify when a change becomes visible to searches. In a service that uses Elasticsearch, for example, indexing a document and refreshing it into a segment visible to search are separate events.

The client supplies “weekday cutoff” after the demo service has resolved the depot and the caller's access group. `analyze` extracts terms for the query builder. They are quoted and combined with `AND`, so the application chooses the full-text operation. Passing that expression through a SQL placeholder supplies it as a value. FTS5 still interprets the embedded search expression, so quoting its terms separately matters. FTS5 analyzes indexed content and query phrases using its own tokenizer. The local analyzer here shapes the expression and is not the FTS5 index analyzer. The SQL checks the scope and current flag before `LIMIT`. FTS5's `bm25()` reports better matches as numerically smaller values, so this query orders ascending and uses the ID as a tie-break. This convention differs from the higher-is-better score in our [Python BM25](QA-3.5-bm25.md#change-the-length-adjustment-and-follow-the-numbers).

For a bare code lookup, the normal catalog index and equality on `error_code` provide exact matching without interpreting the code as a phrase. The fixture's access group is passed by trusted application code. A real retriever derives it from the authenticated user and enforces it on every route. The demo uses a current flag because it answers about current policies. A historical lookup must filter the effective interval for the requested date instead.

Run [`ch3_9_search_engines_in_rag.py`](code/ch3_9_search_engines_in_rag.py) from `docs/RAG/code` with `.venv/bin/python -B ch3_9_search_engines_in_rag.py`.

```python
import sqlite3
from contextlib import closing

from ch3_1_retrieval_problem import CORPUS
from ch3_2_tokenization_and_normalization import analyze
from ch3_8_lexical_strengths_and_blind_spots import ERROR_DOCS


def build_catalog(connection: sqlite3.Connection) -> None:
    code_for = {doc_id: code for code, doc_ids in ERROR_DOCS.items() for doc_id in doc_ids}
    groups = {
        "A-2025": "depot-a", "A-2026": "depot-a", "A-HOL": "depot-a",
        "B-2026": "depot-b", "CARRIER": "carrier",
    }
    connection.executescript("""
        CREATE TABLE documents (
            doc_id TEXT NOT NULL UNIQUE,
            access_group TEXT NOT NULL,
            current INTEGER NOT NULL,
            error_code TEXT,
            body TEXT NOT NULL
        );
        CREATE INDEX documents_error ON documents(error_code, access_group, current);
        CREATE VIRTUAL TABLE handbook USING fts5(body);
    """)
    rows = [
        (doc_id, groups.get(doc_id, "repair"), doc_id != "A-2025", code_for.get(doc_id), body)
        for doc_id, body in CORPUS.items()
    ]
    with connection:
        connection.executemany("INSERT INTO documents VALUES (?, ?, ?, ?, ?)", rows)
        connection.execute("INSERT INTO handbook(rowid, body) SELECT rowid, body FROM documents")


def search(
    connection: sqlite3.Connection, query: str, access_group: str, k: int
) -> list[tuple[str, str]]:
    terms = analyze(query)
    if not terms or k <= 0:
        return []
    expression = " AND ".join('"' + term.replace('"', '""') + '"' for term in terms)
    return connection.execute("""
        SELECT d.doc_id, d.body
        FROM handbook JOIN documents AS d ON d.rowid = handbook.rowid
        WHERE handbook MATCH ? AND d.access_group = ? AND d.current = 1
        ORDER BY bm25(handbook), d.doc_id
        LIMIT ?
    """, (expression, access_group, k)).fetchall()


def lookup_code(connection: sqlite3.Connection, code: str, access_group: str) -> list[str]:
    rows = connection.execute("""
        SELECT doc_id
        FROM documents
        WHERE error_code = ? AND access_group = ? AND current = 1
        ORDER BY doc_id
    """, (code.strip().casefold(), access_group))
    return [doc_id for (doc_id,) in rows]


def main() -> None:
    with closing(sqlite3.connect(":memory:")) as connection:
        build_catalog(connection)
        excerpts = search(connection, "weekday cutoff", "depot-a", 2)
        allowed = lookup_code(connection, "E-4021", "repair")
        disallowed = lookup_code(connection, "E-4021", "depot-a")
        assert excerpts == [("A-2026", CORPUS["A-2026"])]
        assert allowed == ["PRINT-4021", "PRINT-4021-CHECK"]
        assert disallowed == []
        assert search(connection, "", "depot-a", 2) == []
        print("Evidence for the generator:")
        for doc_id, body in excerpts:
            print(f"[{doc_id}] {body}")
        print("Exact code in repair scope:", allowed)
        print("Exact code outside repair scope:", disallowed)


if __name__ == "__main__":
    main()
```

```text
Evidence for the generator:
[A-2026] Depot A weekday dispatch cutoff is 16:00.
Exact code in repair scope: ['PRINT-4021', 'PRINT-4021-CHECK']
Exact code outside repair scope: []
```

The weekday lookup sees both versions in the corpus and returns just `A-2026` in the authorized current scope. The printer code route retrieves two runbook sections for an employee in the repair group and none for a caller with only the Depot A policy group. In this local example the index and metadata are rebuilt together for each run. The text shown is the evidence that would be sent to a generator, which the script does not call.

## Try it yourself

An ingestion job updates the catalog's “current” flags but fixes the corresponding FTS entries an hour later. What could users see during the gap, and how would you test the fix?

**Solution.** Search can miss the new policy if its text is not indexed or retrieve an ID whose indexed text differs from the catalog entry. In a single database, update the linked data atomically. If indexing reaches an external search service asynchronously, track a version and test when a new document becomes searchable and the superseded version stops being eligible. Repeat the check for deletions and permission changes.

Alder can now trace a result from a term in the question to an eligible excerpt in the prompt. When the right document uses words the question never mentions, a different representation can help. [Chapter 4](QA-4-embeddings-and-vector-space.md) examines embeddings with that problem in view.

## Sources

- [SQLite FTS5 Extension](https://www.sqlite.org/fts5.html), SQLite. Defines virtual tables, term and phrase query syntax, and the direction of BM25 ranking scores.
- [Python 3.13: sqlite3](https://docs.python.org/3.13/library/sqlite3.html). Documents connection handling, transactions, and parameter binding.
- [Elasticsearch: Near real-time search](https://www.elastic.co/docs/manage-data/data-store/near-real-time-search). Explains how refresh makes indexed segments searchable.
- [Apache Solr: Introduction to Solr](https://solr.apache.org/guide/solr/latest/getting-started/introduction.html), version 10.1. Identifies Solr as a Lucene-based search server and describes its text search role.

Verified on: 2026-12-16
