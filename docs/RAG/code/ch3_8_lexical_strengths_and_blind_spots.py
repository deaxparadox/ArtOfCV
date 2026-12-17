from ch3_1_retrieval_problem import CORPUS
from ch3_2_tokenization_and_normalization import analyze
from ch3_3_inverted_index import build_index
from ch3_5_bm25 import bm25
from ch3_7_ranked_retrieval_and_top_k import top_k


ERROR_DOCS = {
    "e-4021": ("PRINT-4021", "PRINT-4021-CHECK"),
    "e-4022": ("PRINT-4022",),
}


def exact_code_lookup(code: str) -> tuple[str, ...]:
    return ERROR_DOCS.get(code.strip().casefold(), ())


def rewrite_dispatch_question(query: str) -> str:
    terms = analyze(query)
    last_pickup = ("last", "pickup") in zip(terms, terms[1:])
    if last_pickup and {"depot", "a", "weekday"}.issubset(terms):
        return "depot a weekday dispatch cutoff"
    return query


def main() -> None:
    index, lengths = build_index(CORPUS)
    eligible = {"A-2026", "CARRIER"}
    query = "When is the last pickup at Depot A on a weekday?"
    rewritten = rewrite_dispatch_question(query)
    original_hits = top_k(bm25(index, lengths, query), 1, eligible)
    rewritten_hits = top_k(bm25(index, lengths, rewritten), 1, eligible)

    assert exact_code_lookup(" E-4021 ") == ("PRINT-4021", "PRINT-4021-CHECK")
    assert exact_code_lookup("E-4029") == ()
    assert original_hits[0][0] == "CARRIER"
    assert rewritten_hits[0][0] == "A-2026"
    assert rewrite_dispatch_question("carrier pickup time") == "carrier pickup time"
    print("Exact E-4021:", exact_code_lookup("E-4021"))
    print("Exact E-4029:", exact_code_lookup("E-4029"))
    print("Original top result:", original_hits[0][0])
    print("Scoped rewrite top result:", rewritten_hits[0][0])


if __name__ == "__main__":
    main()
