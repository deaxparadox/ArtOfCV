from dataclasses import dataclass


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    source_span: tuple[str, str, int, int]
    text: str
    relevance: float


def deduplicate(hits: list[Hit]) -> list[Hit]:
    unique = {}
    for hit in sorted(hits, key=lambda row: (-row.relevance, row.chunk_id)):
        unique.setdefault((hit.source_span, hit.text), hit)
    return list(unique.values())


def mmr(
    hits: list[Hit], pairs: dict[frozenset[str], float], k: int, weight: float
) -> list[str]:
    remaining = deduplicate(hits)
    selected = []
    while remaining and len(selected) < k:
        def ordering(hit: Hit) -> tuple[float, str]:
            redundancy = max(
                (pairs[frozenset((hit.chunk_id, name))] for name in selected),
                default=0.0,
            )
            score = weight * hit.relevance - (1 - weight) * redundancy
            return -score, hit.chunk_id

        best = min(remaining, key=ordering) if selected else remaining[0]
        selected.append(best.chunk_id)
        remaining.remove(best)
    return selected


if __name__ == "__main__":
    main_span = ("alder/handbook", "r2", 0, 20)
    hits = [
        Hit("weekday", main_span, "Weekdays: 15:30 UTC.", 0.90),
        Hit("repeat", main_span, "Weekdays: 15:30 UTC.", 0.89),
        Hit("overlap", ("alder/handbook", "r2", 0, 44),
            "Weekdays: 15:30 UTC. Orders wait thereafter.", 0.88),
        Hit("holiday", ("alder/handbook", "r2", 45, 65),
            "Holidays: 13:00 UTC.", 0.72),
    ]
    pairs = {
        frozenset(("weekday", "overlap")): 0.97,
        frozenset(("weekday", "holiday")): 0.35,
        frozenset(("overlap", "holiday")): 0.40,
    }
    unique = [hit.chunk_id for hit in deduplicate(hits)]
    relevance = mmr(hits, pairs, k=2, weight=1.0)
    diverse = mmr(hits, pairs, k=2, weight=0.65)
    assert unique == ["weekday", "overlap", "holiday"]
    assert relevance == ["weekday", "overlap"]
    assert diverse == ["weekday", "holiday"]
    print("After deduplication:", unique)
    print("Relevance only:", relevance)
    print("After MMR:", diverse)
