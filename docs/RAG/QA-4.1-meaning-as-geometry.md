# 4.1 From words to vectors and nearest neighbors

Alder’s keyword retriever can distinguish printer codes and find the exact phrase “dispatch cutoff.” It still struggles when an employee asks, “How late can I place an order for it to leave today?” and the policy says only “same-day dispatch closes at 16:00.” [Section 3.8](QA-3.8-lexical-strengths-and-blind-spots.md) used a rewrite for one known paraphrase. What if the search system could compare these two expressions even before anyone added a rewrite rule?

## Give each passage a position

A **vector** is an ordered list of numbers. A list with two entries can be plotted as a point on a plane. Each entry is a **coordinate**, and the number of coordinates is the vector’s **dimension**. An **embedding** is a representation of an input as a vector, usually produced by a model trained so that useful relationships in the inputs are reflected in the vectors. The **embedding space** is the coordinate space in which those comparisons take place.

Start with coordinates supplied by hand. Give the horizontal axis an illustrative “dispatch policy” strength and the vertical axis a “printer repair” strength. Encode the query as `(3.0, 1.0)`. Put the correct policy at `(3.2, 1.1)`, the carrier schedule at `(2.0, 1.0)`, and the printer page at `(0.5, 3.2)`. These are invented values for the diagram. A learned model can produce hundreds of coordinates, and any one coordinate may have no useful human label.

```text
printer repair
   ^
 3 |   P
 2 |
 1 |            C     Q A
 0 +-------------------------> dispatch policy

 P: printer page   C: carrier schedule
 Q: query          A: Depot A dispatch policy
```

The query and document must share a coordinate system. If one model treats coordinate 1 as a repair feature and another uses coordinate 1 differently, two vectors of the same size still cannot be compared meaningfully. With one compatible encoder, however, we can look for **nearest neighbors**, the documents with the smallest distance to the query under a chosen rule.

## Rank the three candidates

In this example, the coordinates of the depot policy differ from the query by 0.2 and 0.1. Square both differences and add them to get around 0.05. The carrier differs by one unit along just one axis, giving 1.0. The result is **squared Euclidean distance**. Its square root is the straight-line distance. Taking the square root preserves the order among nonnegative values, so the simple scorer can skip it while ranking.

Use Python 3.13 with no extra dependencies. `zip(a, b, strict=True)` pairs the first coordinate of `a` with the first of `b`, and so on. Strict pairing catches accidental comparisons between lists of different lengths rather than silently dropping extra coordinates. After accumulating the sum of squared differences, build one score per passage. `sorted(scores, key=scores.__getitem__)` orders document IDs by their stored distance, with smaller values first. The list is tiny, so this example checks every candidate. Later chapters deal with searching indexes where a full comparison is expensive.

Run [`ch4_1_meaning_as_geometry.py`](code/ch4_1_meaning_as_geometry.py) from `docs/RAG/code` with `.venv/bin/python -B ch4_1_meaning_as_geometry.py`.

```python
from math import isclose


def squared_distance(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    return sum((left - right) ** 2 for left, right in zip(a, b, strict=True))


def main() -> None:
    query = (3.0, 1.0)
    passages = {
        "A-2026": (3.2, 1.1),
        "CARRIER": (2.0, 1.0),
        "PRINT-4021": (0.5, 3.2),
    }
    scores = {doc_id: squared_distance(query, vector) for doc_id, vector in passages.items()}
    ranked_ids = sorted(scores, key=scores.__getitem__)

    assert ranked_ids == ["A-2026", "CARRIER", "PRINT-4021"]
    assert isclose(scores["A-2026"], 0.05)
    assert squared_distance(query, query) == 0
    assert squared_distance(query, (3.1, 1.0)) < scores["A-2026"]
    print("Distance-squared ranking:")
    for doc_id in ranked_ids:
        print(f"{doc_id}: {scores[doc_id]:.2f}")


if __name__ == "__main__":
    main()
```

```text
Distance-squared ranking:
A-2026: 0.05
CARRIER: 1.00
PRINT-4021: 11.09
```

The hand-picked coordinates demonstrate what happens *if* a representation makes the two paraphrases close. They give no evidence that a model will put them there. They also do not encode the date or authorization of the policy. Alder can still apply depot, effective-date, and access constraints before any passage reaches the generator, as in [Section 3.9](QA-3.9-search-engines-in-rag.md).

## Try it yourself

A new holiday policy lands at `(3.1, 1.0)`. Does the nearest-neighbor calculation now choose it over the weekday policy? What else does the retriever need to make the answer valid for an ordinary weekday?

**Solution.** The new distance is about 0.01, which is smaller than 0.05. Geometry puts it first under this scorer. The service still needs an applicable-day filter or another reliable check on policy scope. Closeness captured the topic in this illustration. It did not establish whether the document governs the shipment.

The next question is where useful coordinates come from. [Section 4.2](QA-4.2-from-counts-to-transformers.md) builds from word counts to an actual pretrained encoder.

## Sources

- [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781), Mikolov et al., 2013. Introduces learned word representations evaluated on syntactic and semantic similarities.
- [Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks](https://aclanthology.org/D19-1410/), Reimers and Gurevych, 2019. Describes learned sentence vectors whose similarity can be compared directly.
- [Faiss: MetricType and distances](https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances). Explains squared Euclidean distance and why omitting the square root preserves ranking.

Verified on: 2026-12-16
