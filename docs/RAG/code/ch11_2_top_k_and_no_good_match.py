Hit = tuple[str, float]


def select_hits(candidates: list[Hit], minimum: float, k: int) -> list[str]:
    if k < 0:
        raise ValueError("k must be nonnegative")
    ranked = sorted(candidates, key=lambda hit: (-hit[1], hit[0]))
    return [name for name, score in ranked if score >= minimum][:k]


if __name__ == "__main__":
    examples = [
        ("Explicit weekday", [("holiday", 0.41), ("weekday", 0.78)], "weekday"),
        ("Local paraphrase", [("weekday", 0.60)], "weekday"),
        ("Unsupported Sunday", [("holiday", 0.72)], None),
        ("Empty candidate set", [], None),
    ]
    for label, hits, expected in examples:
        selected = select_hits(hits, minimum=0.65, k=2)
        print(f"{label}: selected={selected}, evidence={expected}")

    assert select_hits([("boundary", 0.65)], 0.65, 1) == ["boundary"]
    assert select_hits([("weekday", 0.60)], 0.65, 2) == []
    assert select_hits([("weekday", 0.78)], 0.65, 0) == []
