from collections.abc import Callable

from ch3_7_ranked_retrieval_and_top_k import top_k


def run_pipeline(
    query: str,
    first_stage: dict[str, float],
    candidate_depth: int,
    pair_score: Callable[[str, str], float],
) -> list[str]:
    candidates = top_k(first_stage, candidate_depth)
    pair_scores = {doc_id: pair_score(query, doc_id) for doc_id, _ in candidates}
    return [doc_id for doc_id, _ in top_k(pair_scores, len(pair_scores))]


def main() -> None:
    query = "How late can Depot A accept an order on a weekday?"
    first_stage = {"A-HOL": 0.86, "CARRIER": 0.81, "A-2026": 0.79}
    pair_values = {"A-HOL": 0.21, "CARRIER": 0.29, "A-2026": 0.96}
    calls = []

    def simulated_pair_score(question: str, doc_id: str) -> float:
        assert question == query
        calls.append(doc_id)
        return pair_values[doc_id]

    short = run_pipeline(query, first_stage, 2, simulated_pair_score)
    assert calls == ["A-HOL", "CARRIER"]
    assert "A-2026" not in short
    print(f"Depth 2: {short} after {len(calls)} pair scores")

    calls.clear()
    wide = run_pipeline(query, first_stage, 3, simulated_pair_score)
    assert calls == ["A-HOL", "CARRIER", "A-2026"]
    assert wide[0] == "A-2026"
    print(f"Depth 3: {wide} after {len(calls)} pair scores")


if __name__ == "__main__":
    main()
