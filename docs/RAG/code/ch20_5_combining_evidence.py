from ch15_alder import Retrievers
from ch20_alder import POLICIES, build_database

if __name__ == "__main__":
    question = "Can I get the delivery fee back for order 1006?"
    for name, score in Retrievers(POLICIES).dense(question, 2):
        print(f"{score:.2f}  {name}: {POLICIES[name]}")


import re

DB = build_database()
DB.row_factory = lambda cur, row: {
    col[0]: value for col, value in zip(cur.description, row)}


QUESTION = "Can I get the delivery fee back for order 1004?"
STAFF = ("alder", "birch")


def gather(question: str, allowed: tuple) -> tuple[dict, str] | None:
    found = re.search(r"order (\d{4})", question, re.IGNORECASE)
    if not found:
        return None
    marks = ",".join("?" * len(allowed))
    order = DB.execute(
        f"SELECT * FROM shipments WHERE order_id = ? "
        f"AND company IN ({marks})",
        (int(found[1]), *allowed)).fetchone()
    if order is None:
        return None
    return order, POLICIES[f"{order['company']}/late"]


if __name__ == "__main__":
    order, policy = gather(QUESTION, STAFF)
    print(order["promised_on"], order["delivered_on"])
    print(policy)
    print(gather("refund for order 1006?", ("alder",)))


from datetime import date


WINDOW_DAYS = {"alder": 14, "birch": 7}  # copied from each policy


def decide(order: dict, today: str) -> str:
    window = WINDOW_DAYS[order["company"]]
    delivered = order["delivered_on"]
    if delivered is None:
        return "undetermined: no delivery in last night's copy"
    if delivered <= order["promised_on"]:
        return "no: delivered on time"
    days = (date.fromisoformat(today) - date.fromisoformat(delivered)).days
    return (f"yes: {days} days since delivery, limit {window}"
            if days <= window else
            f"no: {days} days since delivery, limit {window}")


if __name__ == "__main__":
    for order_id, today in ((1004, "2026-12-02"), (1004, "2026-12-10"),
                            (1003, "2026-12-02"), (1001, "2026-12-02"),
                            (1006, "2026-11-20")):
        order, _ = gather(f"order {order_id}", STAFF)
        print(order_id, today, "->", decide(order, today))


def evidence_block(question: str, allowed: tuple, today: str) -> str:
    found = gather(question, allowed)
    if found is None:
        return "No matching order for this user. Do not guess."
    order, policy = found
    ref = order["order_id"]
    return "\n".join([
        f"[db:shipments/{ref}] promised {order['promised_on']}, "
        f"delivered {order['delivered_on']} (copied nightly)",
        f"[handbook:{order['company']}/late] {policy}",
        f"[computed, today {today}] eligible: {decide(order, today)}",
        "Answer from these lines and cite their labels.",
    ])


if __name__ == "__main__":
    print(evidence_block(QUESTION, STAFF, "2026-12-02"))


def already_refunded(order_id: int) -> bool:
    return DB.execute(
        "SELECT 1 FROM claims WHERE order_id = ? AND reason = 'late'",
        (order_id,)).fetchone() is not None
