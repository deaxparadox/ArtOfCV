TYPES = {
    "Order 1003": "order", "Nordline": "carrier", "Depot B": "depot",
    "Sorter S2": "machine", "Tomas Berg": "person",
}
ALLOWED = {
    "shipped_by": ("order", "carrier"),
    "operates_from": ("carrier", "depot"),
    "uses": ("depot", "machine"),
    "managed_by": ("depot", "person"),
}


def check(head: str, relation: str, tail: str) -> str:
    if relation not in ALLOWED:
        return "unknown relation"
    wanted = ALLOWED[relation]
    got = (TYPES.get(head), TYPES.get(tail))
    return "ok" if got == wanted else f"wrong types {got}"


if __name__ == "__main__":
    for triple in (("Nordline", "operates_from", "Depot B"),
                   ("Depot B", "operates_from", "Nordline"),
                   ("Nordline", "based_near", "Depot B")):
        print(triple, "->", check(*triple))


ALLOWED["firmware_from"] = ("machine", "supplier")
TYPES["Kestrel Systems"] = "supplier"
