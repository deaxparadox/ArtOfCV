from dataclasses import dataclass
from statistics import mean

from ch3_1_retrieval_problem import CORPUS
from ch3_3_inverted_index import build_index
from ch3_5_bm25 import bm25
from ch3_7_ranked_retrieval_and_top_k import top_k
from ch4_2_from_counts_to_transformers import MiniLMEncoder


@dataclass(frozen=True)
class Case:
    name: str
    query: str
    relevant: frozenset[str]
    allowed: set[str] | None = None


CASES = [
    Case("Pickup wording", "When is the last pickup at Depot A on a weekday?", frozenset({"A-2026"})),
    Case(
        "Scoped paraphrase",
        "How late can I place an order for it to leave today?",
        frozenset({"A-2026"}),
        {"A-2026", "CARRIER"},
    ),
    Case("Holiday rule", "What is Depot A's holiday dispatch cutoff?", frozenset({"A-HOL"})),
    Case("Main and follow-up", "E-4021", frozenset({"PRINT-4021", "PRINT-4021-CHECK"})),
    Case("Exact jam code", "E-4022", frozenset({"PRINT-4022"})),
    Case(
        "Follow-up wording",
        "What should I inspect if E-4021 stays after reconnecting?",
        frozenset({"PRINT-4021-CHECK"}),
    ),
    Case("Other depot", "What is the Depot B weekday cutoff?", frozenset({"B-2026"})),
]


def recall_at_two(scores: dict[str, float], case: Case) -> float:
    selected = {doc_id for doc_id, _ in top_k(scores, 2, case.allowed)}
    return len(selected & case.relevant) / len(case.relevant)


def main() -> None:
    index, lengths = build_index(CORPUS)
    encoder = MiniLMEncoder()
    document_vectors = encoder.encode(list(CORPUS.values()))
    query_vectors = encoder.encode([case.query for case in CASES])
    bm25_results = []
    dense_results = []

    for case, query_vector in zip(CASES, query_vectors, strict=True):
        lexical = bm25(index, lengths, case.query)
        dense = dict(zip(CORPUS, map(float, document_vectors @ query_vector), strict=True))
        bm25_results.append(recall_at_two(lexical, case))
        dense_results.append(recall_at_two(dense, case))
        print(f"{case.name}: BM25={bm25_results[-1]:.1f}, MiniLM={dense_results[-1]:.1f}")

    assert bm25_results[1] == 0.0 and dense_results[1] == 1.0
    assert bm25_results[4] == 1.0 and dense_results[4] == 0.0
    print(f"Mean recall@2: BM25={mean(bm25_results):.3f}, MiniLM={mean(dense_results):.3f}")


if __name__ == "__main__":
    main()
