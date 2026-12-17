# 3.6 Precision, recall, and the cost of a wider search

Alder expands the error-code query so the technician can see a broader set of printer runbooks. The initial result explained how to reconnect the printer. The expanded search now also finds the follow-up check if the code persists, but shows the unrelated paper-jam procedure. The team wants to measure both changes. A single “found something” indicator cannot tell it whether the new search helped.

## Judge the result against a question

For “How do I resolve E-4021, including what to do if it comes back?”, two documents are relevant in the small corpus: `PRINT-4021` supplies the first step, and `PRINT-4021-CHECK` supplies the follow-up. This is a **binary relevance judgment**, which labels a document relevant or irrelevant for one particular information need. The entire fixture has been inspected, so we know how many relevant documents exist here. In a large collection, it can be impractical to judge everything. Treating unjudged documents as irrelevant can bias a comparison. Record the coverage of the judgments along with the metric.

**Precision** asks “Of the documents search returned, what fraction were relevant?” **Recall** asks “Of all judged relevant documents, what fraction did search return?” Both use the number of relevant documents retrieved as the numerator. Their denominators answer different questions. Returning everything in a fully judged corpus gives perfect recall for an answerable question, but can make the useful documents hard to find. Returning a single good result can make precision look excellent while missing evidence the user needs.

| Search rule | Relevant retrieved | Returned | Precision | Recall |
|---|---:|---:|---:|---:|
| Require `e-4021` and `offline` | 1 | 1 | 1 / 1 | 1 / 2 |
| Require `e-4021` | 2 | 2 | 2 / 2 | 2 / 2 |
| Accept `e-4021` or `printer` | 2 | 3 | 2 / 3 | 2 / 2 |

Moving from the first rule to the third improves recall and lowers precision. The middle rule improves recall without losing precision on this fixture. The **precision–recall trade-off** describes a frequent consequence of changing the breadth of matching or the score required for inclusion. It is not a fixed bargain when comparing different retrieval methods. More discriminating evidence, such as the exact code here, can improve both metrics.

For retrieval-augmented generation, an irrelevant result can consume context space or distract the answer generator. A missed result can remove a required step from an otherwise correct answer. Use relevance criteria that reflect what the generator needs. For the weekday cutoff, a document should apply to the requested depot, date, and day type. For the repair procedure, retrieving only the first runbook passes a basic hit check while missing the follow-up.

## Count the overlap in code

The Python 3.13 example uses the corpus and index from [Sections 3.1](QA-3.1-retrieval-problem.md) and [3.3](QA-3.3-inverted-index.md), plus the analyzer that the index imports from [Section 3.2](QA-3.2-tokenization-and-normalization.md). `returned` and `relevant` are sets of document IDs, so a repeated copy of the same ID cannot get credit twice. `returned & relevant` computes their intersection, the hits needed by both formulas. Divide by the size of the corresponding set. In this example, a zero denominator returns `None`, representing an undefined fraction. Metrics systems may use a specific zero value or skip undefined queries. Report the convention, especially for queries with no relevant evidence. For those queries, separate checks can measure whether the application abstained or sent irrelevant material to the model.

Run [`ch3_6_precision_and_recall.py`](code/ch3_6_precision_and_recall.py) from `docs/RAG/code` with `.venv/bin/python -B ch3_6_precision_and_recall.py`.

```python
from ch3_1_retrieval_problem import CORPUS
from ch3_3_inverted_index import build_index, posting_ids


def precision_recall(
    returned: set[str], relevant: set[str]
) -> tuple[float | None, float | None]:
    hits = len(returned & relevant)
    precision = hits / len(returned) if returned else None
    recall = hits / len(relevant) if relevant else None
    return precision, recall


def show(value: float | None) -> str:
    return "undefined" if value is None else f"{value:.3f}"


def main() -> None:
    index, _ = build_index(CORPUS)
    code_ids = set(posting_ids(index, "e-4021"))
    offline_ids = set(posting_ids(index, "offline"))
    printer_ids = set(posting_ids(index, "printer"))
    relevant = {"PRINT-4021", "PRINT-4021-CHECK"}
    cases = [
        ("Code AND offline", code_ids & offline_ids, (1.0, 0.5)),
        ("Code only", code_ids, (1.0, 1.0)),
        ("Code OR printer", code_ids | printer_ids, (2 / 3, 1.0)),
        ("No hits", set(), (None, 0.0)),
    ]
    for name, returned, expected in cases:
        precision, recall = precision_recall(returned, relevant)
        assert (precision, recall) == expected
        print(f"{name}: precision={show(precision)}, recall={show(recall)}")

    assert precision_recall({"PRINT-4022"}, set()) == (0.0, None)
    assert precision_recall(set(), set()) == (None, None)


if __name__ == "__main__":
    main()
```

```text
Code AND offline: precision=1.000, recall=0.500
Code only: precision=1.000, recall=1.000
Code OR printer: precision=0.667, recall=1.000
No hits: precision=undefined, recall=0.000
```

## Try it yourself

For the repair question, a partial outage prevents results from coming back. What happens to recall and precision under this example's convention? How would the interpretation change if no applicable handbook entry existed at all?

**Solution.** With two relevant documents and no results, recall is zero. Precision is undefined because there were no retrieved documents to assess. If reviewers determine the corpus has no relevant entry, recall is undefined too. That is an unanswerable query for this corpus. Check that the product can report insufficient evidence instead of treating the query as a normal recall miss.

These calculations compare sets. [Section 3.7](QA-3.7-ranked-retrieval-and-top-k.md) examines what changes when only the first few results reach the model.

## Sources

- [Introduction to Information Retrieval, Section 8.3](https://nlp.stanford.edu/IR-book/pdf/irbookonlinereading.pdf#page=192), Manning, Raghavan, and Schütze, online edition 2009. Defines precision and recall and explains their behavior for broad and narrow retrieval.
- [Text REtrieval Conference: English Relevance Judgments](https://trec.nist.gov/data/reljudge_eng.html), NIST. Describes judging document usefulness against a topic.

Verified on: 2026-12-16
