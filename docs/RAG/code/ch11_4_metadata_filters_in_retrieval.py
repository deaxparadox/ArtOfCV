from dataclasses import dataclass
from datetime import datetime

from ch10_1_exact_vector_search import Vector, exact_top_k


@dataclass(frozen=True)
class Chunk:
    tenant: str
    group: str
    depot: str
    day: str
    start: datetime
    end: datetime | None
    time: str
    vector: Vector


def eligible_ids(
    catalog: dict[str, Chunk], tenant: str, groups: set[str],
    depot: str, day: str, as_of: datetime,
) -> set[str]:
    if as_of.utcoffset() is None:
        raise ValueError("Require a timezone-aware instant")
    return {
        name for name, row in catalog.items()
        if row.tenant == tenant and row.group in groups
        and row.depot == depot and row.day == day
        and row.start <= as_of and (row.end is None or as_of < row.end)
    }


if __name__ == "__main__":
    before = datetime.fromisoformat("2026-12-17T09:50:00Z")
    change = datetime.fromisoformat("2026-12-17T10:00:00Z")
    start = datetime.fromisoformat("2026-01-01T00:00:00Z")
    catalog = {
        "r1": Chunk("alder", "dispatch", "depot-a", "weekday",
                    start, change, "16:00", (0.6, 0.8)),
        "r2": Chunk("alder", "dispatch", "depot-a", "weekday",
                    change, None, "15:30", (0.8, 0.6)),
        "supervisor": Chunk("alder", "supervisor", "depot-a", "weekday",
                            start, None, "17:00", (1.0, 0.0)),
        "birch": Chunk("birch", "dispatch", "depot-a", "weekday",
                       start, None, "14:00", (1.0, 0.0)),
        "holiday": Chunk("alder", "dispatch", "depot-a", "holiday",
                         start, None, "13:00", (1.0, 0.0)),
    }
    vectors = {name: row.vector for name, row in catalog.items()}
    for moment, expected in ((before, "r1"), (change, "r2")):
        scope = eligible_ids(catalog, "alder", {"dispatch"}, "depot-a", "weekday", moment)
        assert scope == {expected}
        result = exact_top_k((1.0, 0.0), vectors, scope, 1)
        name, _ = result[0]
        print(f"{moment:%H:%M} UTC: {name}, cutoff {catalog[name].time}")
    denied = eligible_ids(catalog, "alder", set(), "depot-a", "weekday", change)
    assert exact_top_k((1.0, 0.0), vectors, denied, 1) == []
    print("No authorized group: no hits")
