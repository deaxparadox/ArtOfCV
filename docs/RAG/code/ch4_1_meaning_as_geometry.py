from math import isclose


def squared_distance(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    return sum((left - right) ** 2 for left, right in zip(a, b, strict=True))


def main() -> None:
    query = (3.0, 1.0)
    passages = {
        "A-2026": (3.2, 1.1),
        "CARRIER": (2.0, 1.0),
        "PRINT-4021": (0.5, 3.2),
    }
    scores = {doc_id: squared_distance(query, vector) for doc_id, vector in passages.items()}
    ranked_ids = sorted(scores, key=scores.__getitem__)

    assert ranked_ids == ["A-2026", "CARRIER", "PRINT-4021"]
    assert isclose(scores["A-2026"], 0.05)
    assert squared_distance(query, query) == 0
    assert squared_distance(query, (3.1, 1.0)) < scores["A-2026"]
    print("Distance-squared ranking:")
    for doc_id in ranked_ids:
        print(f"{doc_id}: {scores[doc_id]:.2f}")


if __name__ == "__main__":
    main()
