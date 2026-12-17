# 3.7 Ranked retrieval and choosing the top k results

The weekday search returns every matching policy. Alder's generation step has room for only a couple of excerpts. Sending the full set would consume the evidence budget we built in [Section 2.4](QA-2.4-token-counting-and-budgeting.md). Someone proposes taking the first two results and then discarding anything the user should not see. That order can hide the exact historical policy the employee asked for.

## Choose from the eligible ranked list

**Set retrieval** answers which documents match a condition. **Ranked retrieval** also specifies an order, commonly descending score. **Top-k** selection returns up to `k` items from the front of that order. `k` is a document-count limit. The prompt has a separate limit on tokens, since two long policies may be larger than six small passages.

For “weekday dispatch cutoff,” the BM25 scorer from [Section 3.5](QA-3.5-bm25.md) places `A-2026` and `B-2026` first. They tie because the query terms and document lengths match. Our reproducible tie-break uses the document ID. The third result is the older `A-2025` passage. For a historical Depot A query, that third result is the only eligible item. Applying the historical filter after taking the first two returns no results. Applying it before top-k selection lets the third item take the first slot in the eligible list. The fixture scores across the same index for both cases and changes only the order of filtering and selection. Production authorization decisions belong in a trusted retrieval boundary, before content reaches the model.

## Keep just the front of the order

In the Python 3.13 example, each candidate carries `(doc_id, score)`. The key `(-score, doc_id)` inverts score order so the smallest key represents the best match. If two scores are equal, the ID supplies a deterministic order. `heapq.nsmallest` retrieves the requested number of smallest keys. For small `k`, a bounded heap is a useful way to keep the best candidates seen so far. A **heap** is a structure that keeps an extremal entry accessible without sorting all entries. When processing a stream of `m` candidates with a size-`k` heap, selection typically takes work proportional to `m × log(k)` for `k > 1`, and uses space proportional to `k` for the selection state. A complete sort orders every candidate. This demo still materializes the score dictionary, so the bounded selection does not eliminate the cost of scoring or storing the whole candidate set.

The generator expression inside `top_k` emits just the candidates with allowed IDs, or all candidates when `allowed` is `None`. An empty allowed set means no candidates. A nonpositive `k` returns an empty list in this implementation. Use the modules linked from [Sections 3.1](QA-3.1-retrieval-problem.md) through [3.5](QA-3.5-bm25.md) in the same code folder.

Run [`ch3_7_ranked_retrieval_and_top_k.py`](code/ch3_7_ranked_retrieval_and_top_k.py) from `docs/RAG/code` with `.venv/bin/python -B ch3_7_ranked_retrieval_and_top_k.py`.

```python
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
```

```text
Unfiltered top two: ['A-2026', 'B-2026']
Filter after the cutoff: []
Filter before the cutoff: ['A-2025']
```

## Measure at the depth you actually use

[Section 3.6](QA-3.6-precision-and-recall.md) counted matching evidence in a returned set. **Recall@k** asks how many of all judged relevant documents occur in the first `k` results, divided by the total judged relevant. **Precision@k** measures the fraction of the first `k` slots occupied by relevant documents. In the TREC convention, the denominator is `k` even if fewer results were returned. This differs from dividing by the actual retrieved set size. A historical query with only one relevant document returned at rank 1 therefore has recall@2 of 1 and precision@2 of 0.5 under that convention. If the product then drops oversized excerpts during packing, measure evidence in the final prompt separately. A good search ranking cannot rescue evidence that never reaches the generator.

Try smaller and larger values of `k` on labeled support questions. Exact lookups may need little space, while a repair question may require the main procedure and a follow-up. Increasing `k` can recover useful evidence and also add distracting passages, additional reranking work, and more input tokens. Test those outcomes at the same scope as the real request.

## Try it yourself

For the historical query, the service increases the unfiltered limit from 2 to 3, then applies the date filter. What happens in this fixture? Would that establish a reliable general design?

**Solution.** Rank 3 contains `A-2025`, so it survives. A future document or scoring change can move the applicable policy below rank 3. Filtering before selection protects eligible slots from being taken by irrelevant time periods.

Even a well-chosen limit can only select documents that become candidates. [Section 3.8](QA-3.8-lexical-strengths-and-blind-spots.md) examines which requests go wrong before ranking begins.

## Sources

- [Introduction to Information Retrieval, Section 7.1](https://nlp.stanford.edu/IR-book/pdf/irbookonlinereading.pdf#page=173), Manning, Raghavan, and Schütze, online edition 2009. Discusses efficient candidate scoring and extraction of top results.
- [Python 3.13: heapq](https://docs.python.org/3.13/library/heapq.html#heapq.nsmallest). Defines selection order and explains why bounded selection is appropriate for small result limits.
- [TREC evaluation: Precision at a cutoff](https://github.com/usnistgov/trec_eval/blob/main/m_P.c), NIST's trec_eval repository. Specifies the precision convention when fewer than the requested number of results are returned.

Verified on: 2026-12-16
