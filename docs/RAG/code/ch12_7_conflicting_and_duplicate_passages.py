from dataclasses import dataclass


@dataclass(frozen=True)
class Claim:
    source: str
    depot: str
    kind: str
    start: int
    end: int | None
    authority: int
    value: str


def resolve(claims: list[Claim], as_of: int) -> tuple[str, list[Claim]]:
    eligible = {
        row for row in claims
        if row.depot == "Depot A" and row.kind == "weekday orders"
        and row.start <= as_of and (row.end is None or as_of < row.end)
    }
    if not eligible:
        return "insufficient", []
    strongest = max(row.authority for row in eligible)
    winners = sorted(
        (row for row in eligible if row.authority == strongest),
        key=lambda row: (row.source, row.value),
    )
    values = {row.value for row in winners}
    return (values.pop() if len(values) == 1 else "conflict"), winners


if __name__ == "__main__":
    r2 = Claim("handbook/r2/p4", "Depot A", "weekday orders", 600, None, 2, "15:30")
    candidates = [
        r2, r2,
        Claim("handbook/r1/p2", "Depot A", "weekday orders", 0, 600, 2, "16:00"),
        Claim("handbook/r2/p5", "Depot A", "holiday orders", 0, None, 2, "13:00"),
        Claim("carrier/p1", "Depot A", "carrier collection", 0, None, 2, "17:00"),
        Claim("dispatch-note/p1", "Depot A", "weekday orders", 0, None, 1, "16:00"),
    ]
    override = Claim("approved-memo/p2", "Depot A", "weekday orders",
                     600, None, 2, "16:30")
    for claims, expected in ((candidates, "15:30"), ([*candidates, override], "conflict")):
        status, support = resolve(claims, as_of=600)
        assert status == expected
        assert support.count(r2) == 1
        print(status, [(row.source, row.value) for row in support])
