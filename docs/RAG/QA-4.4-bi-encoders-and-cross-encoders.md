# 4.4 Why a bi-encoder retrieves and a cross-encoder reranks

Alder’s dense search finds policy language even when the question says “leave today.” But the weekday and holiday rules look almost alike. The holiday rule can outrank the weekday rule even though it cannot answer an ordinary weekday ticket. The team wants a closer reading of each promising passage without making the model read thousands of complete query–passage pairs.

## Make the first pass reusable

An **encoder** maps input into a representation. A **bi-encoder** runs the query and the document independently. The two passes can share weights, as in the example from [Section 4.2](QA-4.2-from-counts-to-transformers.md), or use different encoders trained to produce compatible vectors. During indexing, the service computes each passage vector and stores it. During search, it encodes the question once and compares that query vector to stored document vectors. The result is a shortlist. When the query changes, the document vectors remain reusable.

Independence gives the architecture this efficiency. It also means each input has to be compressed before the comparison. The model encoding the weekday policy has no knowledge of which detail a later query will ask about. A similar-looking holiday policy may occupy a nearby region, and a single vector can underrepresent the difference that matters for a particular query.

## Read each proposed pair together

A **cross-encoder** reads both the query and the candidate passage in one forward pass. A **forward pass** runs inputs through a model to obtain its output. The tokenizer typically separates the two sequences with special markers, and the model can apply attention across the two inputs. In a common reranking setup, a final scoring layer converts the contextual result into one relevance score for the pair. This gives the model an opportunity to connect “ordinary weekday” in the query directly with “holiday” in the passage. It can still get that connection wrong. Access control and unambiguous effective-date constraints remain checks for the application.

A **reranker** changes the order of an existing set of candidates. A cross-encoder is a common reranker because its representations depend on the query and the passage together. Swapping the query changes the pair calculation. Batching those calculations can improve throughput, but each pair still needs a score. Alder can compare a query vector with indexed passage vectors, then run a cross-encoder on the most promising candidates. This is useful when deeper comparisons improve the top results enough to justify the additional latency and compute.

```text
index:     passages -> encoder -> stored vectors
                                  |
query:     query -> encoder ----> compare -> shortlist
                                               |
                                               v
                         read each query + passage pair
                                               |
                                               v
                                      reranked results
```

## Test the candidate boundary

The Python 3.13 example supplies illustrative scores for the weekday query. A real bi-encoder or cross-encoder does not run here. The first-stage order is holiday, carrier, then weekday. With a shortlist of two, the weekday passage is absent, so the pair scorer receives only the holiday and carrier passages. With three, it can promote the weekday passage. No second-stage score can recover a passage it never sees.

In `run_pipeline`, [Section 3.7’s selector](QA-3.7-ranked-retrieval-and-top-k.md) chooses the first-stage ID–score pairs. The comprehension calls `pair_score` only for those IDs. That dependency makes the boundary testable. The local `calls` list records the actual pair evaluations, and the fixture raises an error if asked for a different query. The second call to `top_k` sorts the new scores independently of the original ones. The example imports the selector and therefore uses the earlier Chapter 3 files in the same code folder.

Run [`ch4_4_bi_encoders_and_cross_encoders.py`](code/ch4_4_bi_encoders_and_cross_encoders.py) from `docs/RAG/code` with `.venv/bin/python -B ch4_4_bi_encoders_and_cross_encoders.py`.

```python
from collections.abc import Callable

from ch3_7_ranked_retrieval_and_top_k import top_k


def run_pipeline(
    query: str,
    first_stage: dict[str, float],
    candidate_depth: int,
    pair_score: Callable[[str, str], float],
) -> list[str]:
    candidates = top_k(first_stage, candidate_depth)
    pair_scores = {doc_id: pair_score(query, doc_id) for doc_id, _ in candidates}
    return [doc_id for doc_id, _ in top_k(pair_scores, len(pair_scores))]


def main() -> None:
    query = "How late can Depot A accept an order on a weekday?"
    first_stage = {"A-HOL": 0.86, "CARRIER": 0.81, "A-2026": 0.79}
    pair_values = {"A-HOL": 0.21, "CARRIER": 0.29, "A-2026": 0.96}
    calls = []

    def simulated_pair_score(question: str, doc_id: str) -> float:
        assert question == query
        calls.append(doc_id)
        return pair_values[doc_id]

    short = run_pipeline(query, first_stage, 2, simulated_pair_score)
    assert calls == ["A-HOL", "CARRIER"]
    assert "A-2026" not in short
    print(f"Depth 2: {short} after {len(calls)} pair scores")

    calls.clear()
    wide = run_pipeline(query, first_stage, 3, simulated_pair_score)
    assert calls == ["A-HOL", "CARRIER", "A-2026"]
    assert wide[0] == "A-2026"
    print(f"Depth 3: {wide} after {len(calls)} pair scores")


if __name__ == "__main__":
    main()
```

```text
Depth 2: ['CARRIER', 'A-HOL'] after 2 pair scores
Depth 3: ['A-2026', 'CARRIER', 'A-HOL'] after 3 pair scores
```

When diagnosing a real failure, first inspect the shortlist. If the right source is missing there, adjust retrieval, filtering, or candidate depth. If it is present and drops after the pair stage, inspect reranker scores and input length. A model that truncates each pair can lose the last sentence containing the scope. Pair scoring can use a lexical first stage too. Its job is to distinguish candidates already selected, regardless of how they were found.

## Try it yourself

The shortlist contains the applicable weekday policy at rank 20, and the reranker processes only the first 10. Its larger successor is more accurate on individual pairs. Will upgrading it fix this ticket?

**Solution.** The new model still sees ranks 1 through 10. To give it the applicable policy, increase the candidate depth or improve the first-stage rank, for example by applying a known day-type filter before selection. Then measure whether the new reranker promotes it where it matters.

The pair model can learn what counts as a useful connection. [Section 4.5](QA-4.5-contrastive-learning.md) shows how training data also teaches the first-stage encoder to separate close-looking passages.

## Sources

- [Sentence-BERT](https://aclanthology.org/D19-1410/), Reimers and Gurevych, 2019. Explains the cost of joint pair scoring and motivates independent sentence vectors.
- [Dense Passage Retrieval for Open-Domain Question Answering](https://aclanthology.org/2020.emnlp-main.550/), Karpukhin et al., 2020. Describes independently encoding questions and passages for dense first-stage retrieval.
- [Passage Re-ranking with BERT](https://arxiv.org/abs/1901.04085), Nogueira and Cho, 2019. Describes scoring a query and passage jointly as a reranking step.

Verified on: 2026-12-16
