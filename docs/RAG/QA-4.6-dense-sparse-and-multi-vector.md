# 4.6 Dense, sparse, and multi-vector representations

Alder wants search to recognize “cutoff” and to distinguish the word “weekday” from a holiday exception in the same long handbook. It also wants to keep exact code matches intact. A single compact embedding, a set of weighted terms, and several vectors per passage can all help. They make different parts of the text available to the scorer.

## Count how many coordinates you need and how many vectors you keep

A **sparse vector** has many zero coordinates. [Section 3.4](QA-3.4-boolean-and-tf-idf.md) gave each term in the vocabulary a coordinate, even though a short policy uses only a few terms. Store just the nonzero term weights and look up matching coordinates through an inverted index. A **learned sparse representation** also uses a vocabulary-indexed space, but a model predicts which terms or weights to use. SPLADE is one example. It can assign weights to vocabulary terms related to the input even when their literal spelling is missing. Its scores still depend on overlap in the resulting weighted terms, and its index size and query work depend on how many terms stay active.

A **dense vector** typically has values across most coordinates. MiniLM in [Section 4.2](QA-4.2-from-counts-to-transformers.md) returns one dense vector per passage. Its coordinates do not have to correspond to terms. A query and passage can receive a high dot or cosine score without literal overlap. The same pooling that gives storage a predictable shape can soften distinctions between individual details.

A **multi-vector representation** keeps several vectors for one item. An engine may store one dense vector per token, passage subsection, image patch, or another unit. The term describes the number of vectors kept per item, while sparse and dense describe how coordinates are populated. ColBERT, for instance, stores contextualized token vectors and compares them after the query and document have been independently encoded. That is **late interaction**, because cross-input matching takes place at scoring time, after encoding.

| Representation | What the scorer gets | Main cost to inspect |
|---|---|---|
| Sparse term weights | Evidence for each matching term | Active terms and length of their postings |
| One dense vector | One learned comparison for the whole passage | Dimensions per passage and nearest-neighbor search |
| Multiple vectors | Separate comparisons for query and document parts | More stored vectors and comparisons per passage |

## Score independent pieces of one query

Suppose the query carries one vector for “weekday” and another for “cutoff.” In a simplified example, the weekday passage has a strong match for each part. The holiday note repeats the cutoff topic but misses the weekday condition. A pooled average can hide some of this detail. **MaxSim**, the late-interaction scoring pattern used by ColBERT, compares each query vector to the document vectors, keeps that query vector’s largest score, and sums the maxima.

Use query vectors `(1, 0)` and `(0, 1)`. For a weekday passage with document vectors `(0.8, 0.6)` and `(0.6, 0.8)`, the first query vector gets scores 0.8 and 0.6 and keeps 0.8. The second gets 0.6 and 0.8, so it also keeps 0.8. The total is 1.6. The holiday note has two vectors matching only cutoff, so its best scores are 0 and 1, totaling 1. Repeating cutoff does not add another maximum for the missing query part. MaxSim still does not enforce ordering or logical relations among matched pieces. A passage can score well by matching terms in disconnected statements.

Run the Python 3.13 fixture with the dot product from [Section 4.3](QA-4.3-similarity-measures.md). In `sparse_dot`, search over the query’s stored terms and use a default weight of zero for an absent document term. In `maxsim`, the outer loop contributes one score per query vector. The inner expression computes the best match against any document vector. Both fixture vector sets have meaningful lengths already, and the dot product is appropriate for this illustration. Learned representations and optimized indexes require their own documented scoring conventions.

Run [`ch4_6_dense_sparse_and_multi_vector.py`](code/ch4_6_dense_sparse_and_multi_vector.py) from `docs/RAG/code` with `.venv/bin/python -B ch4_6_dense_sparse_and_multi_vector.py`.

```python
from ch4_3_similarity_measures import dot


def sparse_dot(query: dict[str, float], document: dict[str, float]) -> float:
    return sum(weight * document.get(term, 0.0) for term, weight in query.items())


def maxsim(
    query_vectors: tuple[tuple[float, ...], ...],
    document_vectors: tuple[tuple[float, ...], ...],
) -> float:
    if not document_vectors:
        raise ValueError("MaxSim needs at least one document vector")
    return sum(max(dot(q, d) for d in document_vectors) for q in query_vectors)


def main() -> None:
    query_terms = {"weekday": 1.0, "cutoff": 1.0}
    weekday_terms = {"weekday": 0.6, "cutoff": 0.8}
    holiday_terms = {"holiday": 0.6, "cutoff": 0.8}
    sparse_weekday = sparse_dot(query_terms, weekday_terms)
    sparse_holiday = sparse_dot(query_terms, holiday_terms)

    query = ((1.0, 0.0), (0.0, 1.0))
    weekday = ((0.8, 0.6), (0.6, 0.8))
    holiday = ((0.0, 1.0), (0.0, 1.0))
    assert sparse_weekday > sparse_holiday
    assert maxsim(query, weekday) == 1.6
    assert maxsim(query, holiday) == 1.0
    assert maxsim(query, holiday * 3) == 1.0
    print(f"Sparse scores: weekday={sparse_weekday:.1f}, holiday={sparse_holiday:.1f}")
    print(f"MaxSim scores: weekday={maxsim(query, weekday):.1f}, holiday={maxsim(query, holiday):.1f}")


if __name__ == "__main__":
    main()
```

```text
Sparse scores: weekday=1.4, holiday=0.8
MaxSim scores: weekday=1.6, holiday=1.0
```

This demonstration holds the feature values fixed. It shows how the scorers aggregate them, while a retrieval evaluation must test whether the encoder learns useful features. Alder can keep a sparse path for code or exact policy words and compare dense or multi-vector candidates on wording and scope errors. A hybrid design also needs a combination rule. Raw scores on different scales should be calibrated or combined by rank before being treated as comparable.

## Try it yourself

The weekday passage repeats a very strong cutoff match five times. Can those repeats create five scores for one query vector under MaxSim? What if Alder adds five separate query vectors for that same concept?

**Solution.** One query vector contributes only its maximum. Additional copies of the same document vector do not increase that maximum. The outer sum operates over query vectors, so adding similar query vectors can add repeated contributions. The choice of how many query positions to encode and score matters.

Keeping more vectors improves the scorer’s access to detail at a cost. [Section 4.7](QA-4.7-dimensions-and-quantization.md) looks at the trade-off in coordinates and bytes per item.

## Sources

- [SPLADE: Sparse Lexical and Expansion Model for First Stage Ranking](https://arxiv.org/abs/2107.05720), Formal, Piwowarski, and Clinchant, 2021. Explains learned sparse vocabulary weights and expansion.
- [ColBERT](https://arxiv.org/abs/2004.12832), Khattab and Zaharia, 2020. Describes token vectors, late interaction, and the MaxSim scoring rule.
- [Dense Passage Retrieval](https://aclanthology.org/2020.emnlp-main.550/), Karpukhin et al., 2020. Illustrates single-vector retrieval with independently encoded queries and passages.

Verified on: 2026-12-16
