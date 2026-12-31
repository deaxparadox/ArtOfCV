"""Shared Chapter 20 data: an orders database, a rate table and two policies."""
import sqlite3

# order, company, customer, promised, delivered, status, value in cents
SHIPMENTS = (
    (1001, "alder", "Noor", "2026-11-03", "2026-11-03", "delivered", 12000),
    (1002, "alder", "Ivo", "2026-11-05", "2026-11-08", "delivered", 4000),
    (1003, "alder", "Mina", "2026-11-10", None, "in_transit", 25000),
    (1004, "alder", "Noor", "2026-11-20", "2026-11-24", "delivered", 8000),
    (1005, "alder", "Sam", "2026-10-30", "2026-11-02", "delivered", 3000),
    (1006, "birch", "Ada", "2026-11-04", "2026-11-09", "delivered", 9000),
    (1007, "birch", "Lee", "2026-11-12", "2026-11-12", "delivered", 5000),
    (1008, "alder", "Ivo", "2026-11-28", "2026-11-28", "delivered", 6000),
)

# order, company, reason, refund in cents
CLAIMS = (
    (1002, "alder", "damaged", 500),
    (1002, "alder", "late", 300),
    (1004, "alder", "late", 200),
    (1006, "birch", "late", 900),
)

SCHEMA = """
CREATE TABLE shipments (
    order_id INTEGER PRIMARY KEY, company TEXT, customer TEXT,
    promised_on TEXT, delivered_on TEXT, status TEXT, value_cents INTEGER);
CREATE TABLE claims (
    order_id INTEGER, company TEXT, reason TEXT, refund_cents INTEGER);
"""

RATE_CARD = """\
| Zone    | Weight up to | Price | Transit days |
|---------|--------------|-------|--------------|
| Central | 2 kg         | 4.00  | 1            |
| Central | 10 kg        | 7.50  | 1            |
| Central | 25 kg        | 13.00 | 2            |
| North   | 2 kg         | 5.00  | 2            |
| North   | 10 kg        | 9.00  | 2            |
| North   | 25 kg        | 16.50 | 3            |
| South   | 2 kg         | 4.50  | 2            |
| South   | 10 kg        | 8.00  | 2            |
| South   | 25 kg        | 14.00 | 3            |
| Islands | 2 kg         | 9.50  | 4            |
| Islands | 10 kg        | 17.00 | 4            |
| Islands | 25 kg        | 31.00 | 6            |
"""

POLICIES = {
    "alder/late": "Alder refunds the delivery fee for a late parcel if the "
                  "claim is filed within 14 days of delivery.",
    "alder/damage": "Alder customers photograph a damaged parcel before "
                    "opening a claim.",
    "alder/dispatch": "Alder orders placed before 15:30 leave the same day.",
    "birch/late": "Birch gives store credit for a late parcel if the claim "
                  "is filed within 7 days of delivery.",
}


def build_database(path: str = ":memory:") -> sqlite3.Connection:
    db = sqlite3.connect(path)
    db.executescript(SCHEMA)
    db.executemany("INSERT INTO shipments VALUES (?,?,?,?,?,?,?)", SHIPMENTS)
    db.executemany("INSERT INTO claims VALUES (?,?,?,?)", CLAIMS)
    db.commit()
    return db
