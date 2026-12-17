# 3.4 Boolean retrieval, term frequency, and TF-IDF

Alder's support queue gets a second ticket: “printer E-4021.” Three runbook excerpts mention a printer. Two discuss the error code and one is about a paper jam under code E-4022. Requiring both terms works here. What should search do when a technician enters several keywords and expects the useful results first, even if some of the words are missing?

## Match documents with explicit conditions

**Boolean retrieval** combines true-or-false predicates. For this corpus, a term predicate is true when a document contains that term. `printer AND e-4021` means both predicates must be true. Use the postings-list merge from [Section 3.3](QA-3.3-inverted-index.md) to intersect their IDs. `printer OR e-4021` accepts either predicate, so it takes the union. `printer AND NOT e-4021` takes the printer set and removes the documents containing the specified code. A bare `NOT e-4021` needs a defined universe, here the eligible documents in the corpus. It can match many unrelated policies. Negation needs care when a user enters “printer not responding” as prose. Treating natural words as Boolean operators without an explicit query syntax can exclude the very runbook the technician needs.

On the small fixture, AND produces `PRINT-4021` and `PRINT-4021-CHECK`. OR also returns `PRINT-4022`. This broadening can be useful when an excerpt omits a literal form that the query uses. A Boolean result gives a membership decision. It provides no reason to return one member before another.

## Give rare matches more weight

Start with a count. **Term frequency**, written `tf(t,d)`, is the number of times term `t` occurs in document `d` in this example. The paper jam excerpt has two occurrences of “paper.” Its posting gives both the document ID and the count. Raw counts treat any additional match as an equal contribution. Compare “printer,” which appears in three documents, with “e-4021,” which appears in two. Seeing the code narrows the candidate set more than seeing “printer.”

**Document frequency**, written `df(t)`, is the number of distinct documents containing the term. It is the number of entries in that term's postings list. The two occurrences of “paper” in the same excerpt count once toward document frequency. To give rarer terms more influence, **inverse document frequency** or **IDF** applies a logarithm to the ratio between total documents and document frequency. For the simple unsmoothed formula below, a term in every document gets weight zero. A term matching no documents has no postings to score.

```text
N                number of documents in the collection
idf(t)           ln(N / df(t))
weight(t, d)     tf(t, d) * idf(t)
score(d, q)      sum of weight(t, d) over distinct q terms
```

Here `ln` is the natural logarithm. For eight documents, “printer” gets `ln(8/3)`, about 0.981, and “e-4021” gets `ln(8/2)`, about 1.386. Both E-4021 excerpts contain each term once, so their scores are about 2.367. The other runbook gets about 0.981. The tie is genuine under these features. If the engineer wants the first troubleshooting step, use a different signal such as runbook section type or make the question more specific. **TF-IDF** is the product of term frequency and inverse document frequency. TF-IDF implementations can transform counts, normalize document length, or use different formulas for IDF. This small scorer simply adds the term weights.

## Assemble the results from postings

Run this with Python 3.13 and the runnable modules from [Sections 3.1](QA-3.1-retrieval-problem.md), [3.2](QA-3.2-tokenization-and-normalization.md), and [3.3](QA-3.3-inverted-index.md). `dict.fromkeys(analyze(query))` uses the analyzed terms as keys, so it visits each distinct query term once while preserving its first position. The accumulator `scores` starts empty. A matching document gets the current term's weight plus any weights it already received. If we overwrite `scores[doc_id]` instead of adding, the second match for `e-4021` would replace the earlier contribution from “printer.” Finally `sorted` puts higher scores first and uses the ID to resolve exact ties reproducibly. The ID tie-break has no relevance meaning.

Run [`ch3_4_boolean_and_tf_idf.py`](code/ch3_4_boolean_and_tf_idf.py) from `docs/RAG/code` with `.venv/bin/python -B ch3_4_boolean_and_tf_idf.py`.

```python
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
```

```text
AND: ['PRINT-4021', 'PRINT-4021-CHECK']
OR: ['PRINT-4021', 'PRINT-4021-CHECK', 'PRINT-4022']
AND NOT: ['PRINT-4022']
TF-IDF: [('PRINT-4021', 2.367), ('PRINT-4021-CHECK', 2.367), ('PRINT-4022', 0.981)]
```

## Try it yourself

Alder adds four unrelated troubleshooting pages that each mention “printer” but none mention `e-4021`. What happens to the two IDF weights?

**Solution.** `N` increases to 12. “Printer” appears in 7 documents, so its weight becomes `ln(12/7)`, about 0.539. The code still appears in just two documents and increases to `ln(12/2)`, about 1.792. Scores change even when none of the original documents were edited, because IDF uses collection statistics.

The rare code is now weighted appropriately. Raw term frequency can still over-reward a long document repeating “cutoff.” [Section 3.5](QA-3.5-bm25.md) follows that failure and builds the fix.

## Sources

- [Introduction to Information Retrieval, Chapter 1](https://nlp.stanford.edu/IR-book/pdf/irbookonlinereading.pdf#page=42), Manning, Raghavan, and Schütze, online edition 2009. Develops Boolean retrieval over an inverted index.
- [Introduction to Information Retrieval, Section 6.2](https://nlp.stanford.edu/IR-book/pdf/irbookonlinereading.pdf#page=154), Manning, Raghavan, and Schütze, online edition 2009. Defines term frequency, document frequency, and the basic TF-IDF weight.

Verified on: 2026-12-16
