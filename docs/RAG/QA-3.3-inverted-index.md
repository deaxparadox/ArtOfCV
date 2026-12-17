# 3.3 Build an inverted index and walk its postings

Display matters when the support queue is busy. Alder's query “weekday cutoff” currently analyzes every handbook excerpt before testing it. The word “weekday” in the older policy gets rediscovered for every ticket. The document changes much less often than the questions do. Can we do that work once and then start each query from the occurrences?

## Turn the map around

A forward view answers “Which terms are in this document?” An **inverted index** answers “Which documents contain this term?” It has a **dictionary** of searchable terms. Each term points to a **postings list**, a sequence of entries for documents where it occurs. A **posting** is one entry, here a document ID and the term's count in the document. “Paper” appears twice in the jam runbook `PRINT-4022`. The index stores one posting with count 2, so the document appears once when matching and can still contribute a larger frequency when scoring.

```text
term       postings (one entry per matching document)
weekday -> [A-2025:1, A-2026:1, B-2026:1]
cutoff  -> [A-2025:1, A-2026:1, A-HOL:1, B-2026:1]
paper   -> [PRINT-4022:2]
```

To build this view, run the analyzer from [Section 3.2](QA-3.2-tokenization-and-normalization.md) once per document, count repeated terms, and add each count to its term's list. Search can then look up `weekday` and `cutoff`, visiting those lists without reading the text of the printer runbooks. The indexing phase pays for term extraction and storage ahead of time. The search phase touches entries for the query terms. If a term occurs in almost every document, its list can still be long. A retrieval system has to keep the index in sync with updates and deletions, or old results may keep appearing after the document store changes.

## Why the sorted lists help

Alder wants documents containing both “weekday” and “cutoff.” Keep a position in each sorted ID list. Start at `A-2025` on both sides. They match, so append the ID and advance both positions. Repeat for `A-2026`. Now `cutoff` points at `A-HOL` and `weekday` points at `B-2026`. `A-HOL` sorts earlier. Because the other list is already at `B-2026`, its remaining entries cannot contain `A-HOL). Advance only the cutoff position. Both lists now point to `B-2026`. Append it and stop when either list ends.

Each iteration advances at least one position. For lists of lengths `m` and `n`, the linear merge takes at most a number of comparisons proportional to `m + n`. Comparing each ID on one list with each ID on the other may require work proportional to `m × n`. With many required terms, intersecting shorter postings lists first can leave fewer candidates for later intersections. After removing most candidates, some engines can also skip ahead in longer lists.

## Build and query the index

Use Python 3.13 with the corpus from [Section 3.1](QA-3.1-retrieval-problem.md) and the analyzer from [Section 3.2](QA-3.2-tokenization-and-normalization.md). The scripts stay together in `docs/RAG/code`. The `type Postings` declaration names the term-to-postings dictionary type so later functions can refer to it. `Counter` counts equal terms in one analyzed document. The next loop uses `setdefault` to get the list for a term, creating an empty one when needed. It appends `(doc_id, count)` once per distinct term. Visiting documents in sorted ID order also keeps each postings list sorted. The function stores document lengths for later scoring. `posting_ids` uses an empty tuple when a term is absent. That gives a missing term an empty result without a special case inside the merge. In `intersect`, the variables `i` and `j` track the two current positions.

Run [`ch3_3_inverted_index.py`](code/ch3_3_inverted_index.py) from `docs/RAG/code` with `.venv/bin/python -B ch3_3_inverted_index.py`.

```python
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
```

```text
cutoff: ['A-2025', 'A-2026', 'A-HOL', 'B-2026']
weekday: ['A-2025', 'A-2026', 'B-2026']
Both: ['A-2025', 'A-2026', 'B-2026']
paper: [('PRINT-4022', 2)]
```

The index stores counts but no term offsets. It can tell you that both words occur in the same document. To distinguish “weekday cutoff” from a document that puts the words far apart, a **positional index** can store the position of each occurrence. After intersecting IDs for the phrase's terms, check whether their positions differ by the required offsets in each surviving document. That buys adjacency checks at the cost of retaining more data.

## Try it yourself

Add a third required term, `e-4021`, to “weekday AND cutoff”. Which pair of lists would you intersect first?

**Solution.** `e-4021` has two postings. Either comparison with the `weekday` or `cutoff` list yields an empty intersection because the policy IDs and printer IDs do not overlap. Stop at that point. Intersecting the two larger policy lists first would create intermediate candidates the third term eliminates.

The word lists tell us which documents qualify. [Section 3.4](QA-3.4-boolean-and-tf-idf.md) asks how to order several qualifying results.

## Sources

- [Introduction to Information Retrieval, Chapter 1](https://nlp.stanford.edu/IR-book/pdf/irbookonlinereading.pdf#page=42), Manning, Raghavan, and Schütze, online edition 2009. Presents inverted indexes and ordered postings-list intersection.
- [Introduction to Information Retrieval, Chapter 2](https://nlp.stanford.edu/IR-book/pdf/irbookonlinereading.pdf#page=71), Manning, Raghavan, and Schütze, online edition 2009. Discusses skip pointers and positional indexes for phrase queries.

Verified on: 2026-12-16
