from dataclasses import dataclass


@dataclass(frozen=True)
class Candidate:
    chunk_id: str
    title: str
    revision: str
    page: int
    required_group: str
    depot: str
    current: bool
    official: bool
    relevance: float


def rank(
    candidates: list[Candidate], groups: set[str], depot: str
) -> list[tuple[float, Candidate]]:
    eligible = []
    for candidate in candidates:
        if candidate.required_group not in groups:
            continue
        if candidate.depot != depot or not candidate.current:
            continue
        score = candidate.relevance
        if candidate.official:
            score += 0.15
        eligible.append((score, candidate))
    return sorted(eligible, key=lambda item: (-item[0], item[1].chunk_id))


if __name__ == "__main__":
    candidates = [
        Candidate("brief", "Supervisor briefing", "r2", 1,
                  "supervisor", "depot-a", True, False, 0.99),
        Candidate("old", "Dispatch Handbook", "r1", 2,
                  "dispatch", "depot-a", False, True, 0.98),
        Candidate("b", "Depot B Handbook", "r2", 4,
                  "dispatch", "depot-b", True, True, 0.97),
        Candidate("note", "Dispatch note", "r2", 1,
                  "dispatch", "depot-a", True, False, 0.90),
        Candidate("policy", "Dispatch Handbook", "r2", 4,
                  "dispatch", "depot-a", True, True, 0.78),
    ]
    ranked = rank(candidates, {"dispatch"}, "depot-a")
    assert [row.chunk_id for _, row in ranked] == ["policy", "note"]
    assert rank(candidates, set(), "depot-a") == []
    print("Eligible in rank order:", ", ".join(row.chunk_id for _, row in ranked))
    score, winner = ranked[0]
    print(f"{winner.title}, {winner.revision}, p. {winner.page} ({score:.2f})")
