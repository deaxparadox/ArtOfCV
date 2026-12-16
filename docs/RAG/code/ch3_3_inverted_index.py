from collections import Counter

from ch3_1_retrieval_problem import CORPUS
from ch3_2_tokenization_and_normalization import analyze


type Postings = dict[str, list[tuple[str, int]]]


def build_index(corpus: dict[str, str]) -> tuple[Postings, dict[str, int]]:
    index = {}
    lengths = {}
    for doc_id, text in sorted(corpus.items()):
        terms = analyze(text)
        lengths[doc_id] = len(terms)
        for term, frequency in Counter(terms).items():
            index.setdefault(term, []).append((doc_id, frequency))
    return index, lengths


def posting_ids(index: Postings, term: str) -> list[str]:
    return [doc_id for doc_id, _ in index.get(term, ())]


def intersect(left: list[str], right: list[str]) -> list[str]:
    i = j = 0
    matches = []
    while i < len(left) and j < len(right):
        left_id, right_id = left[i], right[j]
        if left_id == right_id:
            matches.append(left_id)
            i += 1
            j += 1
        elif left_id < right_id:
            i += 1
        else:
            j += 1
    return matches


def main() -> None:
    index, _ = build_index(CORPUS)
    cutoff = posting_ids(index, "cutoff")
    weekday = posting_ids(index, "weekday")
    query_result = intersect(cutoff, weekday)
    assert query_result == ["A-2025", "A-2026", "B-2026"]
    assert index["paper"] == [("PRINT-4022", 2)]
    assert intersect(cutoff, posting_ids(index, "unlisted")) == []
    print("cutoff:", cutoff)
    print("weekday:", weekday)
    print("Both:", query_result)
    print("paper:", index["paper"])


if __name__ == "__main__":
    main()
