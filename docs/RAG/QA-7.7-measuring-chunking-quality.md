# 7.7 Measure retrieved evidence and the tokens spent on it

Alder’s fixed windows return two hits for a weekday cutoff query. Both come from the right handbook. One ends after “Depot A” and the other begins with the weekday rule. Together they include all the necessary words, but the second result no longer fits after the first is added to the prompt. A useful comparison has to measure the evidence that survives both retrieval and packing.

## Label evidence in the source, not only chunk IDs

Mark where the support for the answer lives before choosing a chunker. In this fixture the required source span is “Depot A weekday cutoff 15:30.” Labeling a particular chunk ID would tie the evaluation to the very method being compared. A **source span** is an interval in a particular version of the source. A span can be tracked with offsets, a table row ID, or another location that stays meaningful across the experiment.

**Evidence recall** here counts the fraction of labeled source units present in returned chunks. Overlapping copies count once in the recall numerator. Track whether a full answer-bearing span survives in at least one chunk as a separate check. That distinction is important when scattered words alone do not establish their relationship. For answers supported by multiple distinct passages, label each needed span and optionally test whether all required evidence reaches the same prompt. The choice should reflect what the question actually needs.

A prompt can spend tokens on unrelated text or on repeat material. Report the token count of the actual assembled evidence. Count repeated source units separately so they can be inspected even if an overlapping chunk contributed useful material too. In this experiment the relevance labels refer to source words, while the cost counts real `cl100k_base` tokens in the joint text. A source word can map to several tokens, so treat the amount of unlabeled text as a diagnostic and do not convert words directly into costs. In a production report, define any “wasted tokens” measure precisely. It might count repeated positions or tokens in wholly irrelevant passages. Some surrounding material is essential for interpretation even when the answer’s shortest span does not contain it.

## Compare candidates with the same retriever and prompt cap

This Python 3.13 example reuses the window functions from [Section 7.3](QA-7.3-chunk-size-and-overlap.md), the Chapter 3 BM25 implementation, and `tiktoken==0.12.0` from [Section 1.1](QA-1.1-next-token-prediction.md). From `docs/RAG/code`, set `TIKTOKEN_CACHE_DIR="$PWD/.venv/tokenizer-cache"`. The fixture varies the boundaries while keeping the source, query, scoring algorithm, top-k of two, and 12-token evidence cap fixed. BM25 recalculates collection statistics for each resulting index, as it would after an actual rebuild. The token cap covers the plain evidence string with its separators. The transport wrapper, instructions, question, and response reservation are outside that illustrative cap.

`select` renders the chunks, scores them, and walks the ranked candidates. For each candidate it joins the proposed evidence with newlines and checks the whole budget. It skips a chunk if the joined evidence would exceed the cap. The return values keep both the retrieved bounds and the packed bounds. The packer tracks IDs so two identical excerpts at different source locations do not both receive credit when only one fits. `positions` converts each set of spans into unique source word positions. We divide the number of marked positions present by the number marked in the source. The repeated-word count uses retrieved spans before packing, so the trace also shows overlap that may be invisible in the final prompt.

Run [`ch7_7_measuring_chunking_quality.py`](code/ch7_7_measuring_chunking_quality.py) from `docs/RAG/code` with `.venv/bin/python -B ch7_7_measuring_chunking_quality.py`.

```python
from collections.abc import Callable

import tiktoken

from ch3_3_inverted_index import build_index
from ch3_5_bm25 import bm25
from ch3_7_ranked_retrieval_and_top_k import top_k
from ch7_3_chunk_size_and_overlap import covers, windows


type Span = tuple[int, int]


def select(
    units: list[str], spans: list[Span], query: str, limit: int, count: Callable[[str], int]
) -> tuple[list[Span], list[Span], int]:
    offsets = {f"{start}:{end}": (start, end) for start, end in spans}
    corpus = {key: " ".join(units[start:end]) for key, (start, end) in offsets.items()}
    index, lengths = build_index(corpus)
    ranked = [key for key, _ in top_k(bm25(index, lengths, query), 2)]

    packed_ids = []
    packed_text = ""
    for key in ranked:
        trial = f"{packed_text}\n{corpus[key]}" if packed_ids else corpus[key]
        if count(trial) <= limit:
            packed_ids.append(key)
            packed_text = trial
    return [offsets[key] for key in ranked], [offsets[key] for key in packed_ids], count(packed_text)


def positions(spans: list[Span]) -> set[int]:
    return {position for start, end in spans for position in range(start, end)}


def main() -> None:
    units = "Carrier staff confirm loading Depot A weekday cutoff 15:30 local time".split()
    gold = (4, 9)
    relevant = positions([gold])
    query = "Depot A weekday cutoff"
    encoding = tiktoken.get_encoding("cl100k_base")

    def count(text: str) -> int:
        return len(encoding.encode_ordinary(text))

    configurations = [
        ("Fixed", windows(len(units), 6, 0), (0.4, False, 6)),
        ("Overlap", windows(len(units), 6, 2), (1.0, True, 10)),
        ("Sections", [(0, 4), (4, len(units))], (1.0, True, 11)),
    ]
    for name, spans, expected in configurations:
        ranked, packed, tokens = select(units, spans, query, 12, count)
        retrieved = len(positions(ranked) & relevant) / len(relevant)
        delivered = len(positions(packed) & relevant) / len(relevant)
        full_span = any(covers(span, gold) for span in packed)
        repeated = sum(end - start for start, end in ranked) - len(positions(ranked))
        assert retrieved == 1.0
        assert (delivered, full_span, tokens) == expected
        print(f"{name}: retrieval={retrieved:.1f}, packed={delivered:.1f}, complete={full_span}, "
              f"tokens={tokens}, repeated retrieved words={repeated}")

    copies = [(0, 1), (1, 2)]
    ranked, packed, _ = select(["cutoff", "cutoff"], copies, "cutoff", count("cutoff"), count)
    assert ranked == copies and packed == [copies[0]]


if __name__ == "__main__":
    main()
```

```text
Fixed: retrieval=1.0, packed=0.4, complete=False, tokens=6, repeated retrieved words=0
Overlap: retrieval=1.0, packed=1.0, complete=True, tokens=10, repeated retrieved words=2
Sections: retrieval=1.0, packed=1.0, complete=True, tokens=11, repeated retrieved words=0
```

The non-overlapping windows reach full word coverage before packing because the two hits collectively bring all five marked words. At 12 tokens only the first hit survives, so coverage falls to 0.4. The overlapping policy returns one complete chunk early enough to retain it at the same cap. The section-based version also preserves the full span, with an additional local context word. These are measured results for one toy query, not a ranking of general strategies. Notice how using only pre-packing recall would hide the failure in the first setup.

## Turn the fixture into a release experiment

Build a held-out set of representative questions and source spans. Include exact-code lookups, boundary-spanning rules, multi-source cases, and unanswerable questions. Keep the source revision and the access filtering fixed when comparing chunkers. Record empty results as well as successes. For answerable queries, compare evidence availability before ranking, after retrieval, and after prompt assembly. This shows whether a strategy lost the evidence at the cut, ranked it too low, or surfaced it too late in the budget. Measure prompt tokens, duplicate context, indexing cost, and latency under the same workload. If the goal is a better answer, test answer support too. A large chunk that happens to contain the source clause might still distract the model.

## Try it yourself

A configuration gets perfect evidence recall at top 10 but the production prompt only has room for two chunks. What do you need before comparing it with a lower-scoring configuration?

**Solution.** Run both through the same packing rule and token limit, and inspect which complete supporting spans survive. A strategy that ranks the right evidence earlier or returns more focused chunks can produce better final coverage despite a weaker top-10 score.

[Section 7.8](QA-7.8-chunking-mistakes-and-checks.md) adds small regression checks to catch problems in the chunker before they become retrieval metrics.

## Sources

- [Evaluating Chunking Strategies for Retrieval](https://www.trychroma.com/research/evaluating-chunking), Chroma, 2024. Evaluates retrieval using source token overlap and measures related to context efficiency.
- [Is Semantic Chunking Worth the Computational Cost?](https://aclanthology.org/2025.naacl-findings.114/), 2025. Studies chunking with distinct document retrieval, evidence retrieval, and answer generation evaluations.
- [Counting tokens](https://developers.openai.com/api/docs/guides/token-counting), OpenAI. Explains the difference between plain-text counts and the full API input budget.

Verified on: 2026-12-17
