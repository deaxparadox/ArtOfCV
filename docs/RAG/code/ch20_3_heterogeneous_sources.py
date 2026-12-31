from dataclasses import dataclass


@dataclass(frozen=True)
class Evidence:
    source: str   # which system said it
    ref: str      # where to look it up again
    text: str     # what it said
    as_of: str    # how current it is


class SourceDown(Exception):
    """The source could not answer. This is not 'nothing found'."""


from ch15_alder import Retrievers
from ch20_alder import POLICIES, build_database

DB = build_database()
INDEX = Retrievers(POLICIES)


def handbook(question: str, company: str, k: int = 2) -> list[Evidence]:
    hits = [n for n, _ in INDEX.dense(question, len(POLICIES))
            if n.startswith(company + "/")][:k]
    return [Evidence("handbook", n, POLICIES[n], "2026-11-01")
            for n in hits]


def database(order_id: int, company: str) -> list[Evidence]:
    rows = DB.execute(
        "SELECT customer, promised_on, delivered_on, status FROM shipments "
        "WHERE order_id = ? AND company = ?", (order_id, company)).fetchall()
    return [Evidence("database", f"shipments/{order_id}",
                     f"customer {c}; promised {p}; delivered {d}; {s}",
                     "2026-11-30 02:00")
            for c, p, d, s in rows]


if __name__ == "__main__":
    for item in database(1003, "alder"):
        print(item.text, "| as of", item.as_of)
    print(database(1006, "alder"))


from ch15_alder import content

HELP = [
    ("help/17", "How to claim a refund for a late parcel: open the order "
                "and press Claim."),
    ("help/21", "Printing a label again for a parcel."),
    ("help/30", "Refund payments reach your card in five working days."),
]
DB.execute("CREATE VIRTUAL TABLE help USING "
           "fts5(ref UNINDEXED, body, tokenize='porter')")
DB.executemany("INSERT INTO help VALUES (?,?)", HELP)


def help_search(question: str, k: int = 2) -> list[Evidence]:
    words = content(question).split()
    if not words:
        return []
    rows = DB.execute(
        "SELECT ref, body FROM help WHERE help MATCH ? "
        "ORDER BY bm25(help) LIMIT ?",
        (" OR ".join(f'"{w}"' for w in words), k)).fetchall()
    return [Evidence("help", ref, body, "2026-10-01") for ref, body in rows]


if __name__ == "__main__":
    for item in help_search("How do I get a refund for a late parcel?"):
        print(item.ref, item.text)


CARRIER = {1003: "delivered", 1004: "delivered"}


def carrier_get(order_id: int, fail: bool = False) -> tuple[int, dict]:
    if fail:
        return 503, {}
    if order_id not in CARRIER:
        return 404, {}
    return 200, {"status": CARRIER[order_id], "at": "2026-11-30 09:12"}


def tracking(order_id: int, company: str, get=carrier_get) -> list[Evidence]:
    if not database(order_id, company):
        return []
    status, body = get(order_id)
    if status == 404:
        return []
    if status != 200:
        raise SourceDown(f"carrier returned {status}")
    return [Evidence("carrier", f"track/{order_id}", body["status"],
                     body["at"])]


if __name__ == "__main__":
    print(tracking(1003, "alder"))
    print(tracking(1008, "alder"))
    try:
        tracking(1003, "alder", get=lambda i: carrier_get(i, fail=True))
    except SourceDown as error:
        print("down:", error)


AUTHORITY = {"status": ["carrier", "database"]}


def status_of(order_id: int, company: str) -> Evidence | None:
    found = tracking(order_id, company) + database(order_id, company)
    for source in AUTHORITY["status"]:
        for item in found:
            if item.source == source:
                return item
    return None


if __name__ == "__main__":
    best = status_of(1003, "alder")
    print(best.source, "|", best.text, "| as of", best.as_of)


def status_or_stale(order_id, company, get):
    try:
        found = tracking(order_id, company, get)
    except SourceDown as error:
        return database(order_id, company), f"live status unavailable: {error}"
    if found:
        return found, ""
    return database(order_id, company), "carrier has no record; nightly data"
