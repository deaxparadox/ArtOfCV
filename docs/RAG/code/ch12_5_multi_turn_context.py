from dataclasses import dataclass


@dataclass(frozen=True)
class Turn:
    depot: str | None
    day_type: str


def plan(previous_depot: str | None, turn: Turn) -> tuple[str, str] | None:
    depot = turn.depot or previous_depot
    if depot is None:
        return None
    return depot, f"{depot} {turn.day_type} order cutoff"


if __name__ == "__main__":
    # In production these rows come from fresh, scope-checked retrieval.
    policies = {
        ("Depot A", "weekday"): "r2/page-4: 15:30",
        ("Depot A", "holiday"): "r2/page-5: 13:00",
        ("Depot B", "weekday"): "r2/page-6: 17:00",
    }
    confirmed_depot = "Depot A"
    for turn, expected in (
        (Turn(None, "holiday"), "r2/page-5: 13:00"),
        (Turn("Depot B", "holiday"), None),
    ):
        result = plan(confirmed_depot, turn)
        assert result is not None
        depot, query = result
        evidence = policies.get((depot, turn.day_type))
        assert evidence == expected
        print(f"{query}: {evidence or 'no matching evidence'}")

    assert plan(None, Turn(None, "holiday")) is None
    print("No confirmed depot: ask for clarification")
