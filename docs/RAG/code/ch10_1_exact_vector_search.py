from heapq import nsmallest

Vector = tuple[float, ...]


def dot(query: Vector, passage: Vector) -> float:
    return sum(a * b for a, b in zip(query, passage, strict=True))


def exact_top_k(
    query: Vector, vectors: dict[str, Vector], eligible: set[str], k: int
) -> list[tuple[str, float]]:
    if k < 0:
        raise ValueError("k must be nonnegative")
    scores = ((name, dot(query, vectors[name])) for name in eligible)
    return nsmallest(k, scores, key=lambda item: (-item[1], item[0]))


if __name__ == "__main__":
    passages = {
        "weekday": (0.8, 0.6),
        "carrier": (0.6, 0.8),
        "printer": (0.0, 1.0),
        "supervisor": (1.0, 0.0),
    }
    query = (1.0, 0.0)
    visible = {"weekday", "carrier", "printer"}
    result = exact_top_k(query, passages, visible, 2)
    assert result == [("weekday", 0.8), ("carrier", 0.6)]
    assert exact_top_k(query, passages, set(), 2) == []
    assert exact_top_k(query, passages, visible, 0) == []
    print("Top two authorized chunks:", result)
