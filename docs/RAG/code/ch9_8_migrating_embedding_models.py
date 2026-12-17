from dataclasses import dataclass

Vector = tuple[float, ...]


@dataclass(frozen=True)
class Release:
    revision: str
    vectors: tuple[tuple[str, Vector], ...]


def best_match(query: Vector, query_revision: str, index: Release) -> str:
    if query_revision != index.revision:
        raise ValueError("Query and index revisions differ")

    def score(row: tuple[str, Vector]) -> float:
        return sum(left * right for left, right in zip(query, row[1], strict=True))

    return max(index.vectors, key=score)[0]


if __name__ == "__main__":
    old = Release("encoder-a", (("policy", (1, 0)), ("printer", (0, 1))))
    new = Release("encoder-b", (("policy", (0, 1)), ("printer", (1, 0))))
    query_a, query_b = (1, 0), (0, 1)

    # Show what a raw index would return without a compatibility check.
    mixed_scores = {name: vector[1] for name, vector in old.vectors}
    wrong = max(mixed_scores, key=mixed_scores.__getitem__)
    assert wrong == "printer"
    print("New query on old vectors without a guard:", wrong)

    active = old
    in_flight = active
    active = new
    pinned_result = best_match(query_a, in_flight.revision, in_flight)
    new_result = best_match(query_b, active.revision, active)
    assert pinned_result == new_result == "policy"
    print("Pinned old request:", pinned_result)
    print("New request:", new_result)

    try:
        best_match(query_b, new.revision, old)
    except ValueError as error:
        print("Mixed request rejected:", error)
    else:
        raise AssertionError("Mixed embedding revisions were accepted.")
