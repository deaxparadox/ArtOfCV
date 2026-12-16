def pack_evidence(
    window: int,
    fixed_input: int,
    output_reserve: int,
    ranked_passages: list[tuple[str, int]],
) -> tuple[list[str], int]:
    remaining = window - fixed_input - output_reserve
    if remaining < 0:
        raise ValueError("Mandatory input and output reserve exceed the window")

    selected = []
    for passage_id, token_cost in ranked_passages:
        if token_cost > remaining:
            continue
        selected.append(passage_id)
        remaining -= token_cost
    return selected, remaining


def main() -> None:
    passages = [("old-A", 120), ("current-A", 65), ("carrier-note", 40)]
    selected, remaining = pack_evidence(500, 300, 90, passages)
    assert (selected, remaining) == (["current-A", "carrier-note"], 5)
    assert pack_evidence(500, 350, 90, passages) == (["carrier-note"], 20)
    print("Selected:", selected)
    print("Evidence tokens left:", remaining)

    try:
        pack_evidence(500, 420, 90, passages)
    except ValueError as error:
        print("Rejected:", error)
    else:
        raise AssertionError("Expected the oversized fixed input to fail")


if __name__ == "__main__":
    main()
