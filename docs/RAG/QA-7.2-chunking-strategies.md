# 7.2 Choose a chunking strategy that preserves evidence

Alder’s parsed handbook has a weekday section, a holiday section, and a table. A fixed-width splitter can cut through those boundaries and leave the holiday time next to the weekday heading. Alder needs to decide where a useful break is and whether the resulting unit fits the encoder. A neatly parsed section can still be too long.

## Start with the structure the source provides

**Fixed-size chunking** cuts a sequence into windows of a chosen width, measured in characters or tokens. It gives an inexpensive baseline and a predictable maximum width. Its boundaries can bisect a sentence, identifier, or row. **Recursive or separator-based splitting** tries a hierarchy of breaks, such as paragraph breaks before lines and smaller separators. When a piece remains too big it falls back to a finer break. The separator order matters. A final fallback to characters can cut a critical unit.

**Sentence-based chunking** groups whole sentences so a cutoff and its governing condition can stay together. Sentence detection itself can be confused by abbreviations, decimal points, or missing punctuation. **Token-aware chunking** measures the rendered piece with a target tokenizer. It can be combined with sentence boundaries. If a parsed section is small enough, **structure-aware chunking** preserves it. If it is too large, subdivide under the governing heading. For tables and code, the source can supply row or symbol boundaries where ordinary sentence splitting would lose structure.

| Source problem | Candidate boundary |
|---|---|
| Uniform prose without metadata | Fixed windows or a recursive separator hierarchy |
| A policy has conditions in a sequence of sentences | Sentence groups, scoped by heading |
| Tables, lists, and code carry relationships in their layout | Parsed row groups, list groups, or code symbols |
| Headings are missing or unreliable | Topic changes estimated from adjacent text |

## Keep context when boundaries alone are insufficient

A **semantic breakpoint** is a proposed boundary where adjacent passages shift topic. One method embeds neighboring sentence windows and checks whether their similarity drops substantially. That can be useful when a carrier bulletin shifts subjects with no heading. It takes extra encoding work and the weakest similarity may still split a rule from its exception. Keep a token cap and evaluate it against simpler boundaries.

**Hierarchical chunking** keeps links between small children and larger parents. Search can retrieve a precise rule and then supply its governing section when the question needs surrounding context. The material sent to generation must come from the same appropriate version and permission scope. **Proposition-level retrieval** uses short units that express individual facts, ideally in a form that makes sense on its own. Expanding “Orders close at 15:30” into “Depot A’s weekday order intake closes at 15:30” may help retrieval. If the proposition is extracted or generated, it can lose qualifiers or create new claims. Preserve the original source for verification.

**Late chunking** changes when pooling happens in an embedding pipeline. A long-context encoder reads the larger span first and produces vectors for token positions. The system then pools vectors within each chosen chunk span. The embedding for “its cutoff” can retain information drawn from surrounding text. The chunk excerpt sent to the generator may still omit the original subject. This approach needs a compatible encoder and access to token-level representations, beyond an interface that only returns a pooled vector for an entire input.

## Pack sentences under a token limit

Use Python 3.13 and `tiktoken==0.12.0` from [Section 1.1](QA-1.1-next-token-prediction.md). From `docs/RAG/code`, set `TIKTOKEN_CACHE_DIR="$PWD/.venv/tokenizer-cache"`. The example uses `cl100k_base` to count the assembled plain text. For an embedding service, count with its actual tokenizer and input conventions. The fixture provides headings and sentences as parsed inputs, so the code can focus on the packing decision.

The heading plus the first weekday sentence uses 20 tokens. Adding the intake-time sentence raises the candidate to 31, exceeding the limit of 28. The packer closes the first chunk. The heading, intake sentence, and route exception sentence now fit as a second chunk with 25 tokens. Each new sentence is tested together with the heading first. If that alone exceeds the budget, the function raises an explicit error so the caller can choose a finer semantic boundary. The holiday section is passed to a separate call. The heading and separators are counted in each rendered candidate.

Run [`ch7_2_chunking_strategies.py`](code/ch7_2_chunking_strategies.py) from `docs/RAG/code` with `.venv/bin/python -B ch7_2_chunking_strategies.py`.

```python
from collections.abc import Callable

import tiktoken


def render(heading: str, units: list[str]) -> str:
    return heading + "\n" + " ".join(units)


def pack_section(
    heading: str, sentences: list[str], limit: int, count: Callable[[str], int]
) -> list[str]:
    chunks = []
    pending = []
    for sentence in sentences:
        if count(render(heading, [sentence])) > limit:
            raise ValueError("One sentence and its heading exceed the token budget")
        candidate = [*pending, sentence]
        if pending and count(render(heading, candidate)) > limit:
            chunks.append(render(heading, pending))
            pending = [sentence]
        else:
            pending = candidate
    if pending:
        chunks.append(render(heading, pending))
    return chunks


def main() -> None:
    encoding = tiktoken.get_encoding("cl100k_base")

    def count(text: str) -> int:
        return len(encoding.encode_ordinary(text))

    weekday = [
        "Orders received before 15:30 qualify for same-day dispatch.",
        "Use the intake time in the depot's time zone.",
        "Check any signed route exceptions separately.",
    ]
    chunks = pack_section("Depot A / Weekday", weekday, 28, count)
    chunks += pack_section("Depot A / Holiday", ["The holiday cutoff is 13:00."], 28, count)
    assert [count(chunk) for chunk in chunks] == [20, 25, 15]
    assert pack_section("Depot A / Weekday", [], 28, count) == []
    print("Trial weekday first pair:", count(render("Depot A / Weekday", weekday[:2])))
    for chunk in chunks:
        heading, _, body = chunk.partition("\n")
        print(f"{count(chunk)} tokens: {heading} | {body}")

    try:
        pack_section("Depot A / Weekday", weekday, 19, count)
    except ValueError as error:
        print("Oversized sentence:", error)
    else:
        raise AssertionError("An oversized sentence should not be silently cut")


if __name__ == "__main__":
    main()
```

```text
Trial weekday first pair: 31
20 tokens: Depot A / Weekday | Orders received before 15:30 qualify for same-day dispatch.
25 tokens: Depot A / Weekday | Use the intake time in the depot's time zone. Check any signed route exceptions separately.
15 tokens: Depot A / Holiday | The holiday cutoff is 13:00.
Oversized sentence: One sentence and its heading exceed the token budget
```

## Try it yourself

A single sentence that exceeds the cap includes a cutoff, carrier restriction, and holiday exception. What can Alder do before cutting at a fixed token position?

**Solution.** Look for clause boundaries and keep the conditions with the rules they limit. If the clauses can be labeled separately, index them and keep links to the full rule. If the smaller spans cannot be understood alone, expand to the enclosing authorized section when preparing the generation input. Verify that the answer still distinguishes ordinary policy from the exception.

[Section 7.3](QA-7.3-chunk-size-and-overlap.md) traces what an overlapping window can recover when trustworthy boundaries are hard to find.

## Sources

- [LangChain: Splitting recursively](https://docs.langchain.com/oss/python/integrations/splitters/recursive_text_splitter). Describes separator order and choices of length measure.
- [LlamaIndex: Node parser modules](https://developers.llamaindex.ai/python/framework/module_guides/loading/node_parsers/modules/). Documents sentence, semantic, and hierarchical splitting.
- [Dense X Retrieval](https://arxiv.org/abs/2312.06648), Chen et al., 2024. Studies proposition-level retrieval units.
- [Late Chunking](https://arxiv.org/abs/2409.04701), Günther et al., 2025 revision. Describes encoding a longer span before pooling individual chunk representations.

Verified on: 2026-12-17
