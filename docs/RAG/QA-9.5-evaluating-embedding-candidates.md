# 9.5 Evaluate retrieval on questions Alder actually receives

One team sees a top leaderboard score and proposes replacing Alder’s search. Another person types an obscure error code and gets the right answer from the existing index. Both observations are useful. A public benchmark compares performance across its own tasks. Alder needs a corpus, questions, and evidence judgements that resemble its own traffic.

Start by recording which passage supports a good answer. For “Depot A holiday cutoff,” the gold passage is the holiday rule. A page that mentions Depot A and a time can still be wrong. For larger evaluations, ask reviewers to identify all acceptable evidence and mark scope, effective date, and access rules. A **slice** is a subset of queries with a shared characteristic. Keep slices for paraphrases, identifiers, cross-language requests, historical cases, and questions whose supporting passages do not exist. Split training and test data by related document family, incident, or time boundary so close variants of a test case cannot quietly land in training.

## 9.5 Measure whether useful evidence fits in the result budget

With `k = 1`, the system gets one chance. **Hit@1** here is the fraction of questions whose one labeled passage lands first. With multiple relevant passages, **recall@k** measures what fraction of the labeled relevant set appears in the first `k` results. Two required passages with only one retrieved give recall of one half, even if Hit@k is successful. If the service needs both pieces for an answer, also measure whether the complete evidence survives packing as in [Section 7.7](QA-7.7-measuring-chunking-quality.md). For questions with no relevant evidence, define a separate expected behaviour, such as abstaining, and measure wrong answers on those cases.

The experiment uses the pinned MiniLM encoder from [Section 4.2](QA-4.2-from-counts-to-transformers.md) and the lexical [BM25 implementation](QA-3.5-bm25.md). Use Python 3.13 and the pinned packages and ONNX artifacts specified in Section 4.2. Both approaches see the same five short passages, already authorized for this fixture. Each query has one labeled passage. Start with `QUERIES`: each row names a slice, the user text, and the expected chunk. Then build a lexical index and encode the passages once. Since MiniLM normalizes vectors to length one, the matrix-vector product `passages @ vector` gives one cosine similarity per passage. Pair each score back with its ID, sort highest first with an ID tie break, then count the exact evidence match. BM25 can return an empty list and that contributes zero.

Run [`ch9_5_evaluating_embedding_candidates.py`](code/ch9_5_evaluating_embedding_candidates.py) from `docs/RAG/code` with `.venv/bin/python -B ch9_5_evaluating_embedding_candidates.py`.

```python
from ch3_3_inverted_index import build_index
from ch3_5_bm25 import bm25
from ch4_2_from_counts_to_transformers import MiniLMEncoder


CORPUS = {
    "weekday": "Depot A weekday orders close at 15:30 for same-day dispatch.",
    "holiday": "Depot A holiday orders close at 13:00.",
    "printer-reset": "E-4021: restart the label printer and check its connection.",
    "printer-jam": "E-4022: clear the paper jam in the label printer.",
    "pickup": "The carrier collects loaded vans at 17:00.",
}
QUERIES = [
    ("paraphrase", "How late can I buy something and have it go out today?", "weekday"),
    ("holiday", "Depot A holiday cutoff", "holiday"),
    ("exact-code", "E-4021", "printer-reset"),
    ("French", "À quelle heure le transporteur vient-il chercher les colis ?", "pickup"),
]


def ordered(scores: dict[str, float]) -> list[str]:
    return sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))


def top_hit(ranked: list[str], expected: str) -> int:
    return int(expected in ranked[:1])


if __name__ == "__main__":
    ids = list(CORPUS)
    index, lengths = build_index(CORPUS)
    encoder = MiniLMEncoder()
    passages = encoder.encode(list(CORPUS.values()))
    questions = encoder.encode([query for _, query, _ in QUERIES])
    bm25_hits = dense_hits = 0

    for (slice_name, query, expected), vector in zip(QUERIES, questions, strict=True):
        lexical = ordered(bm25(index, lengths, query))
        dense = ordered(dict(zip(ids, passages @ vector, strict=True)))
        bm25_hits += top_hit(lexical, expected)
        dense_hits += top_hit(dense, expected)
        first_lexical = lexical[0] if lexical else "(none)"
        print(f"{slice_name}: expected={expected}, BM25={first_lexical}, MiniLM={dense[0]}")

    assert top_hit([], "weekday") == 0
    assert ordered({"weekday": 0.8, "holiday": 0.8}) == ["holiday", "weekday"]
    print(f"Hit@1: BM25={bm25_hits}/{len(QUERIES)}, MiniLM={dense_hits}/{len(QUERIES)}")
```

```text
paraphrase: expected=weekday, BM25=printer-reset, MiniLM=holiday
holiday: expected=holiday, BM25=holiday, MiniLM=holiday
exact-code: expected=printer-reset, BM25=printer-reset, MiniLM=printer-reset
French: expected=pickup, BM25=(none), MiniLM=pickup
Hit@1: BM25=2/4, MiniLM=3/4
```

The MiniLM run missed the paraphrase by taking the holiday rule. It found the English carrier schedule for the one French question. BM25 returned no matches there. The exact-code query succeeded on both paths. The overall difference is one query and gives little basis for a deployment decision. In particular, success on one French query does not establish language coverage. Adding one more similar error code or a different way of asking the carrier question could change the pattern.

To compare two embedding candidates, keep the evidence units, labels, authorization scope, and result budget fixed. Encode the same corpus independently for each model, using each model’s required preparation. Compare first with exact vector scoring, as in the fixture, then with the planned production index settings. That separates encoder failures from the cost and recall effects of approximate search, explored in Chapter 10. Time ingestion and online queries separately. If you also change chunk boundaries to exploit a model’s longer input, compare against stable source spans so the changed number of chunk IDs cannot by itself improve the metric.

## Try it yourself

Alder adds many easy holiday lookups to the test. The overall score rises, but the paraphrase and exact-code results stay the same. Has retrieval improved?

**Solution.** The measured mix changed. Compare systems on the same labeled questions and report results by slice as well as overall. A production-weighted score can be useful if its weights reflect intended traffic. A critical slice can still have its own acceptance threshold.

When recurring misses survive ordinary scope, chunk, and lexical fixes, Alder has evidence to investigate domain adaptation in [Section 9.6](QA-9.6-domain-adaptation-and-fine-tuning.md).

## Sources

- [MTEB: Massive Text Embedding Benchmark](https://arxiv.org/abs/2210.07316), Muennighoff and colleagues, 2023. Describes evaluating embeddings across multiple task types and using task-specific metrics.
- [BEIR: A Heterogenous Benchmark for Zero-shot Evaluation of Information Retrieval Models](https://arxiv.org/abs/2104.08663), Thakur and colleagues, 2021. Describes comparing retrieval systems across datasets and domains.
- [all-MiniLM-L6-v2 model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), Sentence Transformers. Describes the encoder and its normalization example.

Verified on: 2026-12-17
