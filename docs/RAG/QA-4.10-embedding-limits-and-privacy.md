# 4.10 Embedding failure modes and the privacy of vectors

Alder’s vector search identifies the right topic and still returns two passages that disagree about whether an order can ship. One sentence differs from the other by a single word, “not.” The same service finds a policy with a cutoff just 30 minutes later than the actual one, and a near-identical printer code gets mistaken for the right one. Similarity is useful for finding candidates. These errors show which other decisions the system needs to make.

## Small text differences can have large operational effects

**Negation** reverses or limits the meaning of a proposition, as in “orders can ship” and “orders cannot ship.” Most of the surrounding words remain the same, so vectors can remain close. NevIR, a research benchmark for negation in information retrieval, tests whether systems rank the appropriate member of a pair of documents differentiated by negation. A high average on ordinary topics gives little evidence on such paired cases. For Alder, label both sides of the rule and test whether the intended passage is selected for a query that makes the distinction relevant.

Hours, amounts, versions, and identifiers pose a related problem. A passage with the cutoff 16:30 can be highly similar to a passage with 16:00. The similarity says little about whether a 16:05 order qualifies. Keep a typed timestamp, its applicable day and timezone, and the rule about inclusivity when the data source provides them. The application can compare the order time with the applicable value. When the value comes from text alone, extract it with provenance and validate it before acting. For a code such as E-4021, use the exact indexed field from [Section 3.9](QA-3.9-search-engines-in-rag.md). Similarity can contribute candidates for descriptions around the code.

## Inspect what the model scores as similar

Use the same pinned MiniLM encoder and local dependencies as [Section 4.2](QA-4.2-from-counts-to-transformers.md). The fixture creates pairs of fictional sentences differing only in negation, cutoff, or code. In the code pair, the description is deliberately held fixed despite the changed code. The unrelated printer sentence gives one reference point for scale. `texts` flattens the pairs so the model can encode them in one batch. Entries at positions `2 * pair_index` and `2 * pair_index + 1` belong to the same pair. Their dot product is cosine because the encoder returns unit vectors. We keep the exact text fixed across runs to isolate changes in the encoder and its settings.

Run [`ch4_10_embedding_limits_and_privacy.py`](code/ch4_10_embedding_limits_and_privacy.py) from `docs/RAG/code` with `.venv/bin/python -B ch4_10_embedding_limits_and_privacy.py`.

```python
from ch4_2_from_counts_to_transformers import MiniLMEncoder


def main() -> None:
    pairs = [
        (
            "Negation",
            "Depot A orders can ship after 16:00.",
            "Depot A orders cannot ship after 16:00.",
        ),
        (
            "Cutoff number",
            "Depot A weekday dispatch cutoff is 16:00.",
            "Depot A weekday dispatch cutoff is 16:30.",
        ),
        (
            "Error identifier",
            "E-4021: label printer offline.",
            "E-4022: label printer offline.",
        ),
        (
            "Unrelated",
            "Depot A orders can ship after 16:00.",
            "Power-cycle the label printer after a jam.",
        ),
    ]
    texts = [text for _, left, right in pairs for text in (left, right)]
    vectors = MiniLMEncoder().encode(texts)
    scores = []
    for pair_index, (label, _, _) in enumerate(pairs):
        i = 2 * pair_index
        score = float(vectors[i] @ vectors[i + 1])
        scores.append(score)
        print(f"{label}: {score:.3f}")

    assert all(score > scores[-1] for score in scores[:-1])
    assert all(score < 1.0 for score in scores[:-1])


if __name__ == "__main__":
    main()
```

```text
Negation: 0.911
Cutoff number: 0.993
Error identifier: 0.994
Unrelated: 0.073
```

All three meaningful edits left the two sentences much closer than the unrelated pair. The example measures pair similarity. To evaluate ranking, label queries that need one member of each pair and measure whether that member is retrieved above its competitor. This matters in the same way as the [exact-code case](QA-4.9-embedding-benchmarks.md) where MiniLM returned neighbors from the wrong error family. A high score is best used as one ranking signal. An equality filter, a policy rule, or validation against the source can enforce the exact distinction where the application has the information to do so.

## Detect when the documents or queries move out of domain

An embedding model is **out of domain** when the language or relationships it sees differ materially from what it learned or what the team evaluated it on. **Domain drift** is the change in that workload over time. If Alder adds another warehouse, its operators may say “trailer close” for the handoff time rather than the order acceptance deadline. A model can rank the wrong policy even though it performed well on the original depot’s language. Check new sites and terminology against labeled examples. Keep model changes separate from data or analyzer changes when comparing runs, following [Section 2.8](QA-2.8-reproducibility-and-replay.md). Examine failures by site, language, date, and question type. Those breakdowns are more informative than assuming a change in average cosine means a decline in relevance.

## Protect the representations along with their sources

**Embedding inversion** is the recovery of properties of the original input, or sometimes its text, from an embedding. Research has demonstrated substantial reconstruction under particular experimental conditions. The degree of leakage depends on the encoder, data, and assumptions. An embedding is derived from the source and can retain sensitive information even when its coordinates are unreadable to a person. Protect an embedding index with appropriate access controls, limit exports, and apply retention and deletion policies to derived data alongside document text. If Alder needs to redact order references before embedding, test how that changes retrieval on authorized tickets as well. Choosing a smaller dimension or quantized format changes the representation, and neither choice by itself establishes a privacy guarantee.

## Try it yourself

Alder gets two policies whose bodies differ only in “may” versus “may not.” The vector index scores both very highly for the same question. What evidence should the system collect before promising a shipment?

**Solution.** Establish which policy version and scope govern the order. Preserve the exact sentence and check its polarity and any conditions. Use an explicit rule if the governing policy is represented structurally. If the sources genuinely conflict and applicability cannot be established, report the conflict or ask for clarification.

Alder now has several ways to find evidence and a way to test where each fails. The quality of the eventual answer depends on the retriever, the constraints that determine what it can return, and the generator’s handling of the evidence. [Chapter 5](README.md#chapter-5-what-rag-is-and-what-it-is-not) brings those components together.

## Sources

- [NevIR: Negation in Neural Information Retrieval](https://aclanthology.org/2024.eacl-long.139/), Weller, Lawrie, and Van Durme, 2024. Describes retrieval tests based on documents that differ by negation.
- [BEIR](https://arxiv.org/abs/2104.08663), Thakur et al., 2021. Evaluates how retrieval systems generalize across domains and tasks.
- [Text Embeddings Reveal (Almost) As Much As Text](https://aclanthology.org/2023.emnlp-main.765/), Morris et al., 2023. Demonstrates reconstruction and sensitive information recovery under specific embedding inversion evaluation conditions.
- [all-MiniLM-L6-v2 model card at the pinned revision](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/README.md). Identifies the encoder used in the local experiment.

Verified on: 2026-12-16
