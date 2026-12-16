from math import log

from ch3_1_retrieval_problem import CORPUS
from ch3_2_tokenization_and_normalization import analyze
from ch3_3_inverted_index import Postings, build_index, intersect, posting_ids


def tf_idf(index: Postings, document_count: int, query: str) -> dict[str, float]:
    scores = {}
    for term in dict.fromkeys(analyze(query)):
        postings = index.get(term)
        if not postings:
            continue
        idf = log(document_count / len(postings))
        for doc_id, term_frequency in postings:
            scores[doc_id] = scores.get(doc_id, 0.0) + term_frequency * idf
    return scores


def main() -> None:
    index, _ = build_index(CORPUS)
    printer_ids = posting_ids(index, "printer")
    code_ids = posting_ids(index, "e-4021")
    both = intersect(printer_ids, code_ids)
    either = sorted(set(printer_ids) | set(code_ids))
    printer_without_code = sorted(set(printer_ids) - set(code_ids))
    assert both == ["PRINT-4021", "PRINT-4021-CHECK"]
    assert either == ["PRINT-4021", "PRINT-4021-CHECK", "PRINT-4022"]
    assert printer_without_code == ["PRINT-4022"]

    scores = tf_idf(index, len(CORPUS), "printer E-4021")
    ordered = sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))
    assert ordered == either
    assert tf_idf(index, len(CORPUS), "printer E-4021 E-4021") == scores
    assert tf_idf(index, len(CORPUS), "unlisted") == {}
    print("AND:", both)
    print("OR:", either)
    print("AND NOT:", printer_without_code)
    print("TF-IDF:", [(doc_id, round(scores[doc_id], 3)) for doc_id in ordered])


if __name__ == "__main__":
    main()
