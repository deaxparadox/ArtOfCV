# 7.1 Why split documents into chunks?

Alder’s PDF parser now preserves the Depot A weekday cutoff of 15:30. The search team indexes the entire handbook as one record. An employee asks when same-day orders close. The handbook is returned, but the material offered to the model starts with several pages of carrier procedures. In the embedding path, the cutoff never reached the encoder because it was beyond the configured input limit. The evidence survived parsing and still went missing before retrieval.

## Choose what one search result represents

A **chunk** is part of a source document stored or retrieved as a unit. **Retrieval granularity** describes the size and kind of that unit. A handbook, section, paragraph, or table row can each be a search result. [Section 3.1](QA-3.1-retrieval-problem.md) treated short passages as documents for search. Here we decide how to create those passages from the material that [Chapter 6](QA-6-data-sources-and-ingestion.md) prepared.

A full handbook preserves its surroundings when displayed, but a search that returns it gives further work to the application or the model. A cutoff question can bring back dozens of unrelated procedures. Sending all of them consumes the [generator’s input budget](QA-1.4-context-window.md). Splitting by section lets search return the cutoff without the carrier procedures when the question is about the cutoff alone.

Smaller units can lose context that the page layout provided. A fragment reading “Orders close at 15:30” leaves out the depot and day type if those facts appeared only in the heading. The reader needs the number and scope together. For Alder, a useful initial unit is a local block that preserves the cutoff, its heading, and any nearby condition needed to interpret it. [Section 7.4](QA-7.4-lost-chunk-context.md) follows cases where the most useful search unit still needs surrounding evidence.

```text
handbook
  |
  +--> carrier procedures
  +--> Depot A / Weekday -> cutoff 15:30
  +--> Depot A / Holiday -> cutoff 13:00
```

## Check the embedding limit independently of the generator

An **embedding model** turns input into vectors that can be compared, as in [Chapter 4](QA-4-embeddings-and-vector-space.md). It has its own input limit. Some clients reject oversized input. Others **truncate** it by dropping tokens outside the configured window. A truncated input can still yield an apparently valid embedding of an incomplete record. More room in the generator cannot recover evidence excluded before embedding. A lexical index can preserve terms at the end of a long document, but it still has the coarse-result and prompt-noise problem.

Use Python 3.13 and the pinned MiniLM tokenizer from [Section 4.2](QA-4.2-from-counts-to-transformers.md). The script disables settings loaded with the tokenizer so the baseline count includes the whole input without padding. Then it applies the explicit 256-token truncation used for the encoder in Chapter 4. The fixture repeats a carrier sentence to push the weekday clause beyond that boundary. `has_span` checks successive token-ID slices for the exact token sequence for “15:30”. The whole input has the sequence before truncation and loses it afterward. The separately encoded weekday section retains it. The script runs the tokenizer alone. Its result measures input coverage; an embedding retrieval test would still need to score and rank actual vectors.

Run [`ch7_1_why_chunk_documents.py`](code/ch7_1_why_chunk_documents.py) from `docs/RAG/code` with `.venv/bin/python -B ch7_1_why_chunk_documents.py`.

```python
from pathlib import Path

from tokenizers import Tokenizer


WEEKDAY = "Depot A / Weekday policy. Same-day dispatch closes at 15:30."
CARRIER = "Carrier staff scan each parcel and confirm its route before loading. "


def has_span(tokens: list[int], target: list[int]) -> bool:
    return any(tokens[i:i + len(target)] == target for i in range(len(tokens) - len(target) + 1))


def main() -> None:
    assets = Path(__file__).resolve().parent / ".venv" / "models" / "minilm"
    tokenizer = Tokenizer.from_file(str(assets / "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    target = tokenizer.encode("15:30", add_special_tokens=False).ids
    handbook = CARRIER * 35 + WEEKDAY
    full_ids = tokenizer.encode(handbook).ids

    tokenizer.enable_truncation(max_length=256)
    clipped_ids = tokenizer.encode(handbook).ids
    chunk_ids = tokenizer.encode(WEEKDAY).ids
    assert target and len(full_ids) > 256 and len(clipped_ids) == 256
    assert has_span(full_ids, target)
    assert not has_span(clipped_ids, target)
    assert has_span(chunk_ids, target)

    print(f"Whole handbook before truncation: {len(full_ids)} tokens")
    print(f"Whole handbook after truncation: {len(clipped_ids)} tokens")
    print("Cutoff remains in truncated handbook:", has_span(clipped_ids, target))
    print(f"Weekday chunk: {len(chunk_ids)} tokens; cutoff present={has_span(chunk_ids, target)}")


if __name__ == "__main__":
    main()
```

```text
Whole handbook before truncation: 438 tokens
Whole handbook after truncation: 256 tokens
Cutoff remains in truncated handbook: False
Weekday chunk: 18 tokens; cutoff present=True
```

The right granularity depends on the question. An employee comparing weekday and holiday rules needs more than a weekday chunk. The retriever may have to return several chunks or their common parent section. Starting small works when the answer fits the unit or the system can join the pieces it needs.

## Try it yourself

Alder raises the embedding limit and the cutoff now falls inside the part of the full handbook used for embedding. What disadvantage remains for a narrowly scoped question?

**Solution.** A single handbook vector still represents many topics. The retrieved handbook can contain far more text than the model needs, while sending it can leave less room for other evidence. Compare it with a section-sized unit that keeps the rule and its scope on representative support requests.

[Section 7.2](QA-7.2-chunking-strategies.md) starts with usable boundaries and explains what to do when a block exceeds the token budget.

## Sources

- [all-MiniLM-L6-v2 model card at the pinned revision](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/README.md). Describes intended passage inputs and default truncation.
- [Dense X Retrieval: What Retrieval Granularity Should We Use?](https://arxiv.org/abs/2312.06648), Chen et al., 2024. Studies indexing and retrieval at different granularities.
- [Lost in the Middle: How Language Models Use Long Contexts](https://aclanthology.org/2024.tacl-1.9/), Liu et al., 2024. Evaluates how the position of evidence in long inputs can affect language-model use.

Verified on: 2026-12-17
