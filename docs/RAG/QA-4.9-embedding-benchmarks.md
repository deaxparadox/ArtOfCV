# 4.9 What embedding benchmarks can tell you about retrieval

Alder’s team finds an embedding model with a strong public benchmark score. It wants to replace the existing keyword retriever. The purchase question is more specific than “Does this model produce good embeddings?” The team needs current policies, exact error codes, and enough evidence to answer the occasional paraphrase.

## Read the score in the context of its task

**MTEB**, the Massive Text Embedding Benchmark, evaluates embeddings across several tasks, including retrieval, semantic text similarity, clustering, and classification. A model can be better at placing pairs of equivalent sentences close together and still perform worse at retrieving a passage for a short query over a large collection. Retrieval often compares text with different roles. The query states an information need, and the document supplies evidence. The two need not be paraphrases of each other. The multilingual extension of MTEB makes language breakdowns available across a much wider sampling of tasks and languages.

Before using an aggregate score, check the benchmark and edition, which tasks and languages enter the aggregate, how the model was prompted, and whether the model may have trained on overlapping data. Examine the retrieval subset, relevant language pairs, and the scores on datasets closer to your task. For a reported **nDCG@10**, the metric called normalized discounted cumulative gain gives more credit to relevant items at the top of the first ten results and divides by the score of an ideal ranking. That is different from [Recall@k](QA-3.7-ranked-retrieval-and-top-k.md), which asks how much judged evidence is available within a cutoff. A public result at 10 can hide different behavior when the product sends only two passages to the model. BEIR, another public benchmark, explicitly spans different retrieval datasets and domains. A score on that mix still leaves Alder’s local scope and error-code rules to test.

## Run both candidates against the same tickets

Use the same eight documents from [Section 3.1](QA-3.1-retrieval-problem.md) and seven labeled search cases. The ambiguous same-day query comes from a ticket already scoped to Depot A’s weekday policy and the carrier note. That same allowed set is applied to both retrievers. The other cases illustrate ranking across the broader fixture. Compare the original BM25 function from [Section 3.5](QA-3.5-bm25.md) with exact dense search using the pinned MiniLM model installed in [Section 4.2](QA-4.2-from-counts-to-transformers.md). **Exact dense search** scores all document vectors rather than asking an approximate index for the nearest candidates. That keeps approximate search errors out of the comparison.

Encode each passage once. The resulting rows form a matrix. For each query vector, `document_vectors @ query_vector` multiplies the matrix by the query, calculating one dot product per document. The trace pairs each score with the ID at the same position. `top_k` applies the allowed set and takes up to two results. The set intersection in `recall_at_two` counts how many required sources made it. The E-4021 case needs both the main and follow-up runbooks, so finding just one would earn 0.5. The final results average the per-question recall values, giving each question equal weight. Use Python 3.13, the pinned model and dependencies from Section 4.2, and the linked Chapter 3 scripts in the same code folder.

Run [`ch4_9_embedding_benchmarks.py`](code/ch4_9_embedding_benchmarks.py) from `docs/RAG/code` with `.venv/bin/python -B ch4_9_embedding_benchmarks.py`.

```python
from dataclasses import dataclass
from statistics import mean

from ch3_1_retrieval_problem import CORPUS
from ch3_3_inverted_index import build_index
from ch3_5_bm25 import bm25
from ch3_7_ranked_retrieval_and_top_k import top_k
from ch4_2_from_counts_to_transformers import MiniLMEncoder


@dataclass(frozen=True)
class Case:
    name: str
    query: str
    relevant: frozenset[str]
    allowed: set[str] | None = None


CASES = [
    Case("Pickup wording", "When is the last pickup at Depot A on a weekday?", frozenset({"A-2026"})),
    Case(
        "Scoped paraphrase",
        "How late can I place an order for it to leave today?",
        frozenset({"A-2026"}),
        {"A-2026", "CARRIER"},
    ),
    Case("Holiday rule", "What is Depot A's holiday dispatch cutoff?", frozenset({"A-HOL"})),
    Case("Main and follow-up", "E-4021", frozenset({"PRINT-4021", "PRINT-4021-CHECK"})),
    Case("Exact jam code", "E-4022", frozenset({"PRINT-4022"})),
    Case(
        "Follow-up wording",
        "What should I inspect if E-4021 stays after reconnecting?",
        frozenset({"PRINT-4021-CHECK"}),
    ),
    Case("Other depot", "What is the Depot B weekday cutoff?", frozenset({"B-2026"})),
]


def recall_at_two(scores: dict[str, float], case: Case) -> float:
    selected = {doc_id for doc_id, _ in top_k(scores, 2, case.allowed)}
    return len(selected & case.relevant) / len(case.relevant)


def main() -> None:
    index, lengths = build_index(CORPUS)
    encoder = MiniLMEncoder()
    document_vectors = encoder.encode(list(CORPUS.values()))
    query_vectors = encoder.encode([case.query for case in CASES])
    bm25_results = []
    dense_results = []

    for case, query_vector in zip(CASES, query_vectors, strict=True):
        lexical = bm25(index, lengths, case.query)
        dense = dict(zip(CORPUS, map(float, document_vectors @ query_vector), strict=True))
        bm25_results.append(recall_at_two(lexical, case))
        dense_results.append(recall_at_two(dense, case))
        print(f"{case.name}: BM25={bm25_results[-1]:.1f}, MiniLM={dense_results[-1]:.1f}")

    assert bm25_results[1] == 0.0 and dense_results[1] == 1.0
    assert bm25_results[4] == 1.0 and dense_results[4] == 0.0
    print(f"Mean recall@2: BM25={mean(bm25_results):.3f}, MiniLM={mean(dense_results):.3f}")


if __name__ == "__main__":
    main()
```

```text
Pickup wording: BM25=1.0, MiniLM=0.0
Scoped paraphrase: BM25=0.0, MiniLM=1.0
Holiday rule: BM25=1.0, MiniLM=1.0
Main and follow-up: BM25=1.0, MiniLM=1.0
Exact jam code: BM25=1.0, MiniLM=0.0
Follow-up wording: BM25=1.0, MiniLM=1.0
Other depot: BM25=1.0, MiniLM=1.0
Mean recall@2: BM25=0.857, MiniLM=0.714
```

In this run MiniLM found the scoped paraphrase where BM25 had no hits. BM25 kept the exact E-4022 runbook within two results, while MiniLM returned two nearby E-4021 passages. The two cases expose different strengths even before averaging. The summaries describe these seven fictional queries and this snapshot. No public MTEB benchmark was run here, and a seven-question comparison is too small for a production choice.

## Make a comparison the release can answer

Start from representative queries and label the supporting sources with domain reviewers. Include paraphrases and exact lookups, competing policy versions, language pairs you serve, and a separate set of questions lacking evidence. Keep a held-out set away from tuning and use the same corpus, scope, and evaluation convention for all candidates. Measure recall at the real candidate depth and inspect the final passage set after filtering and prompt packing. Track latency and cost separately, then test the full answer flow. Only evaluating the exact vector scan misses possible errors introduced by the index, the reranker, or the generator. Comparing only generated answers can conceal which stage changed.

## Try it yourself

A larger model improves mean Recall@2 while getting worse on exact error-code tickets. Support considers those tickets especially costly to mishandle. How would you evaluate the release?

**Solution.** Keep the aggregate, then report the code-lookup slice and enforce a criterion for it. Compare the larger model with a structured code route or a hybrid strategy. Hold permissions, source versions, and candidate depth fixed for the comparison. The release decision needs evidence that the model meets the error-code requirement as well as helping on paraphrases.

[Section 4.10](QA-4.10-embedding-limits-and-privacy.md) takes a closer look at the small changes in language and data that can break a good-looking retrieval score.

## Sources

- [MTEB: Massive Text Embedding Benchmark](https://aclanthology.org/2023.eacl-main.148/), Muennighoff et al., 2023. Documents multiple embedding task families and retrieval-specific evaluation.
- [MMTEB: Massive Multilingual Text Embedding Benchmark](https://arxiv.org/abs/2502.13595), Enevoldsen et al., 2025. Extends evaluation across tasks and languages and describes multilingual task coverage.
- [BEIR: A Heterogenous Benchmark for Zero-shot Evaluation of Information Retrieval Models](https://arxiv.org/abs/2104.08663), Thakur et al., 2021. Compares retrieval methods across a diverse set of datasets.
- [all-MiniLM-L6-v2 model card at the pinned revision](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/README.md). Identifies the encoder used in the local comparison.

Verified on: 2026-12-16
