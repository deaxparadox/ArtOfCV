# 3.5 BM25 and the diminishing value of repeated terms

Alder imports a routing reference that repeats the word “cutoff” six times. It discusses routing steps but contains no Depot A time. The short policy says “cutoff” once and gives the exact time. For the one-word query “cutoff,” the raw-count TF-IDF scorer from [Section 3.4](QA-3.4-boolean-and-tf-idf.md) gives the reference six times as much weight as the short policy. Both documents share the same IDF for this term. It is the linear frequency multiplier that sends the wrong document to the top.

## Replace the straight line with a saturating contribution

The first occurrence changes our knowledge substantially. Before it, we had no lexical match. The second might be useful. The sixth is weaker additional evidence. **Term saturation** means each additional occurrence increases a term's contribution by less than the previous one. One way to achieve it is to divide the count by the count plus a positive constant. At a fixed document length, doubling the count increases both the numerator and the denominator.

**BM25**, a ranking function developed in the Okapi line of retrieval research, uses a saturating frequency factor and accounts for document length. Longer documents can accumulate more occurrences simply because there are more places for the term to appear. **Length normalization** adjusts the effect of counts according to document length relative to the collection average. It need not punish every longer document equally. The parameter `b` controls how strongly that adjustment operates.

```text
f         occurrences of query term t in document d
dl        length of d in analyzed tokens
avgdl     mean document length in analyzed tokens
K         k1 * (1 - b + b * dl / avgdl)
TF factor (k1 + 1) * f / (f + K)
score     sum over query terms of IDF(t) * TF factor
```

`k1` controls saturation. With positive `k1` and fixed length, as `f` grows large the factor approaches `k1 + 1`. At `k1 = 0`, any present term gets factor 1 regardless of how often it occurs. At average length, `dl / avgdl = 1` and `K = k1` for any `b`. With `k1 = 1.2`, a frequency of 1 yields factor 1 at that length. A frequency of 2 gives about 1.375 and a frequency of 6 gives about 1.833. Frequency still matters, but six matches contribute less than twice what one match contributes in this example. Set `b = 0` and `K` ignores length. As `b` rises toward 1, a short document gets a smaller denominator and a long document a larger one, given the same term count.

For IDF, use the positive form `ln(1 + (N - df + 0.5) / (df + 0.5))`, where `N` counts documents and `df` counts documents containing the term. This is the IDF form documented for Lucene 10.3.1. The example uses one contribution per distinct query term. Different BM25 implementations can vary in IDF and score scaling, as well as in their treatment of field length and query terms. A BM25 score is a ranking signal. It does not provide the probability that the result supports the answer.

## Change the length adjustment and follow the numbers

The augmented corpus has nine documents, including the 150-token routing reference. Their mean length is about 24.44 tokens. For “cutoff,” which occurs in five documents, the IDF is about 0.598. The 8-token policy has `f = 1` and `K ≈ 0.595`. Its frequency factor rises to about 1.380. The routing reference has `f = 6` but its larger `K ≈ 5.823` reduces the factor to about 1.116. Multiplying by the shared IDF gives about 0.825 and 0.667. The ordering reverses. With `b = 0`, saturation alone still gives the routing reference more weight because it has more occurrences.

Use Python 3.13 and the corpus, analyzer, index, and TF-IDF scorer from [Sections 3.1–3.4](QA-3.4-boolean-and-tf-idf.md). The scripts are linked on their respective pages and run together in `docs/RAG/code`. `lengths` maps document IDs to the analyzed lengths already recorded when building the index. For each query term, compute IDF once with `log1p`, which calculates `ln(1 + x)`. The inner loop follows the postings and adds each document's weighted frequency factor to its running score. This small implementation computes average length from the whole mapping on each call. A real engine maintains collection statistics for reuse.

Run [`ch3_5_bm25.py`](code/ch3_5_bm25.py) from `docs/RAG/code` with `.venv/bin/python -B ch3_5_bm25.py`.

```python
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
```

```text
Analyzed lengths: policy=8, notes=150
Mean length: 24.44
Raw TF-IDF: policy=0.588, notes=3.527
BM25 without length: policy=0.598, notes=1.096
BM25: policy=0.825, notes=0.667
```

The experiment establishes the effect of the change in this corpus. The short holiday and Depot B policies can still score as well as the weekday Depot A policy for the bare term “cutoff.” Matching and ranking can reduce the cost of reading irrelevant text. Eligibility rules about depot and effective date still need to select the applicable policy.

## Try it yourself

The team sets `b = 0` and `k1 = 0`. For the query “cutoff,” what happens to the short policy and the long routing reference?

**Solution.** Both contain the term, so both get frequency factor 1 and the same IDF. Length and repetition now make no difference. A deterministic tie-break might consistently place one first, but this query and scorer still contain no evidence preference for the active Depot A version.

[Section 3.6](QA-3.6-precision-and-recall.md) measures whether ranking changes bring the right evidence into the results people actually use.

## Sources

- [Okapi at TREC-3](https://www.govinfo.gov/content/pkg/GOVPUB-C13-d699463c79d4d121368989f2bb1864fc/pdf/GOVPUB-C13-d699463c79d4d121368989f2bb1864fc.pdf#page=120), Robertson et al., 1994. Describes the Okapi work on frequency and length weighting.
- [The Probabilistic Relevance Framework: BM25 and Beyond](https://scispace.com/pdf/the-probabilistic-relevance-framework-290mics7xy.pdf), Robertson and Zaragoza, 2009. Explains the derivation and variants of BM25.
- [Lucene 10.3.1: BM25Similarity](https://lucene.apache.org/core/10_3_1/core/org/apache/lucene/search/similarities/BM25Similarity.html). Documents the positive IDF form and the roles of `k1` and `b`.

Verified on: 2026-12-16
