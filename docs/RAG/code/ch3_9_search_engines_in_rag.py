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
