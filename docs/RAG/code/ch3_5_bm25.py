from math import isfinite, log1p

from ch3_1_retrieval_problem import CORPUS
from ch3_2_tokenization_and_normalization import analyze
from ch3_3_inverted_index import Postings, build_index
from ch3_4_boolean_and_tf_idf import tf_idf


def bm25(
    index: Postings, lengths: dict[str, int], query: str, *, k1: float = 1.2, b: float = 0.75
) -> dict[str, float]:
    if not isfinite(k1) or k1 < 0 or not 0 <= b <= 1:
        raise ValueError("Expected finite k1 >= 0 and 0 <= b <= 1")

    document_count = len(lengths)
    total_length = sum(lengths.values())
    if not total_length:
        return {}
    average_length = total_length / document_count

    scores = {}
    for term in dict.fromkeys(analyze(query)):
        postings = index.get(term)
        if not postings:
            continue
        document_frequency = len(postings)
        idf = log1p((document_count - document_frequency + 0.5) / (document_frequency + 0.5))
        for doc_id, frequency in postings:
            length_ratio = lengths[doc_id] / average_length
            normalization = k1 * (1 - b + b * length_ratio)
            tf_factor = (k1 + 1) * frequency / (frequency + normalization)
            scores[doc_id] = scores.get(doc_id, 0.0) + idf * tf_factor
    return scores


def main() -> None:
    routing = "Cutoff " * 6 + "Carrier routing reference notes. " * 36
    index, lengths = build_index({**CORPUS, "ROUTING-NOTES": routing})
    query = "cutoff"
    baseline = tf_idf(index, len(lengths), query)
    without_length = bm25(index, lengths, query, b=0)
    with_length = bm25(index, lengths, query)
    policy, reference = "A-2026", "ROUTING-NOTES"
    assert baseline[reference] > baseline[policy]
    assert without_length[reference] > without_length[policy]
    assert with_length[reference] < with_length[policy]
    assert bm25({}, {}, query) == {}
    print(f"Analyzed lengths: policy={lengths[policy]}, notes={lengths[reference]}")
    print(f"Mean length: {sum(lengths.values()) / len(lengths):.2f}")
    for label, scores in [
        ("Raw TF-IDF", baseline), ("BM25 without length", without_length), ("BM25", with_length)
    ]:
        print(f"{label}: policy={scores[policy]:.3f}, notes={scores[reference]:.3f}")


if __name__ == "__main__":
    main()
