from ch20_alder import RATE_CARD

LINES = RATE_CARD.strip().splitlines()
HEADER, ROWS = LINES[:2], LINES[2:]

if __name__ == "__main__":
    print("\n".join(LINES[8:12]))


def cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip("|").split("|")]


NAMES = cells(HEADER[0])


def bare(row: str) -> str:
    return row


def with_header(row: str) -> str:
    return "\n".join([*HEADER, row])


def key_value(row: str) -> str:
    pairs = (f"{name}: {value}" for name, value in zip(NAMES, cells(row)))
    return "Alder parcel rates. " + "; ".join(pairs)


if __name__ == "__main__":
    print(with_header(ROWS[10]))
    print(key_value(ROWS[10]))


from ch15_alder import Retrievers

LOOKUPS = [  # question, row number
    ("price to send 8 kg to the Islands", 10),
    ("how long does a 1 kg parcel to the North take", 3),
    ("cost of a 20 kg parcel to the South", 8),
    ("2 kg to Central price", 0), ("10 kg North rate", 4),
    ("delivery days for 25 kg to the Islands", 11),
    ("South 2 kg transit time", 6), ("Central 25 kg price", 2),
    ("10 kg Islands", 10), ("25 kg North", 5),
    ("10 kg South price", 7), ("10 kg Central", 1),
]


def index(style) -> Retrievers:
    return Retrievers({f"row{i:02}": style(r) for i, r in enumerate(ROWS)})


if __name__ == "__main__":
    for style in (bare, with_header, key_value):
        search = index(style)
        for label, find in (("dense", search.dense),
                            ("keyword", search.sparse)):
            places = []
            for question, row in LOOKUPS:
                names = [name for name, _ in find(question, 12)]
                wanted = f"row{row:02}"
                places.append(names.index(wanted) + 1
                              if wanted in names else 99)
            print(f"{style.__name__:12}{label:8} first "
                  f"{sum(p == 1 for p in places):2}/12  top three "
                  f"{sum(p <= 3 for p in places):2}/12")


if __name__ == "__main__":
    search = index(key_value)
    for name, _ in search.dense("which zones take more than 3 days", 4):
        print(cells(ROWS[int(name[3:])])[::3])


import sqlite3


def load(rows: list[str]) -> sqlite3.Connection:
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE rates (zone TEXT, max_kg REAL, "
               "price REAL, days INTEGER)")
    for row in rows:
        zone, weight, price, days = cells(row)
        db.execute("INSERT INTO rates VALUES (?,?,?,?)",
                   (zone, float(weight.split()[0]), float(price), int(days)))
    return db


if __name__ == "__main__":
    db = load(ROWS)
    print(db.execute("SELECT zone, max_kg, days FROM rates "
                     "WHERE days > 3").fetchall())
    print(db.execute("SELECT max_kg, price FROM rates WHERE "
                     "zone = 'Islands' AND max_kg >= 8 "
                     "ORDER BY max_kg LIMIT 1").fetchone())


def fill_down(rows: list[str]) -> list[str]:
    zone, filled = "", []
    for row in rows:
        first, *rest = cells(row)
        zone = first or zone
        filled.append("| " + " | ".join([zone, *rest]) + " |")
    return filled
