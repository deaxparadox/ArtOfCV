from heapq import nsmallest

from ch3_1_retrieval_problem import CORPUS
from ch3_3_inverted_index import build_index
from ch3_5_bm25 import bm25


def top_k(
    scores: dict[str, float], k: int, allowed: set[str] | None = None
) -> list[tuple[str, float]]:
    if k <= 0:
        return []
    candidates = (
        (doc_id, score)
        for doc_id, score in scores.items()
        if allowed is None or doc_id in allowed
    )
    return nsmallest(k, candidates, key=lambda item: (-item[1], item[0]))


def main() -> None:
    index, lengths = build_index(CORPUS)
    scores = bm25(index, lengths, "weekday dispatch cutoff")
    allowed = {"A-2025"}

    first_two = top_k(scores, 2)
    late = [doc_id for doc_id, _ in first_two if doc_id in allowed]
    early = [doc_id for doc_id, _ in top_k(scores, 2, allowed)]
    assert [doc_id for doc_id, _ in first_two] == ["A-2026", "B-2026"]
    assert first_two[0][1] == first_two[1][1]
    assert late == []
    assert early == ["A-2025"]
    assert top_k(scores, 2, set()) == top_k(scores, 0) == []
    print("Unfiltered top two:", [doc_id for doc_id, _ in first_two])
    print("Filter after the cutoff:", late)
    print("Filter before the cutoff:", early)


if __name__ == "__main__":
    main()
