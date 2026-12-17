# 7.8 Catch chunking errors before publishing an index

A new splitter passes its size checks on every test document. It cut across “Depot A / Weekday,” leaving the second fragment with a partial heading and a perfectly readable 15:30 cutoff. The extractor was correct. The splitter also preserved every character somewhere. Both tests passed because neither asked whether the meaning could still be retrieved intact.

## Test the boundary that carries the rule

Blind character cuts are useful as a baseline because they are simple to implement. They stop at a character count, which tells you neither whether a whole rule survived nor whether the chunk fits the target tokenizer. Cutting raw bytes at arbitrary positions can additionally split a UTF-8 character. Some tokenizers also split character encodings across token boundaries. Whenever you convert a slice back to text, preserve valid characters and check that its offsets still identify the source span. Lay out the accepted source representation first. Character offsets into normalized extracted text cannot be used directly as byte offsets into a PDF.

Document structure gives a useful constraint. Keep a governing heading with a rule, a table value with its column and row labels, and a reply with the original question or a link to its authorized parent. A reader can then tell whether “15:30” refers to Depot A weekdays or to a competing policy. Use fallback rules for an oversized block, as in [Section 7.2](QA-7.2-chunking-strategies.md). A hard cap may force a smaller chunk, but it does not remove the need for a way to recover the surrounding evidence.

## Check three promises separately

**Source coverage** asks whether the chunk spans leave any unintended gaps in the agreed source text. **Lineage** asks whether each stored excerpt can be traced to the correct revision and offsets. **Evidence preservation** asks whether particular source relationships survive as usable evidence. For Alder’s ordinary weekday policy, mark the span covering both the heading and cutoff as protected. A protected span is a range that this fixture expects to appear whole in at least one chunk. Larger applications may use links to fetch complete parent evidence. Test the actual query-to-context path when the required span crosses several intentionally separate chunks.

The Python 3.13 fixture contains two blocks separated by a blank line. `Span` stores a revision identifier, character bounds, and the corresponding text. `check_chunks` compares each payload with the original slice, sorts ranges by start, and tracks the furthest covered end. An overlap is fine, whereas starting after that end means some source text never appears. Count the complete rendered input with its prefix. The example uses `tiktoken==0.12.0` and `cl100k_base` from [Section 1.1](QA-1.1-next-token-prediction.md). From `docs/RAG/code`, set `TIKTOKEN_CACHE_DIR="$PWD/.venv/tokenizer-cache"`. Actual encoder counts and limiting special tokens depend on the embedding model.

The character windows are valid slices and fit the example cap. They still cut through the protected interval. The structure-aware version cuts at the paragraph break before the policy heading, so the rule remains intact. Another check attaches a longer prefix to show that a chunk can fit in isolation and fail once the searchable input is built. Because overlap, prefix length, and source spans measure different things, the validator reports them at their respective boundaries.

Run [`ch7_8_chunking_mistakes_and_checks.py`](code/ch7_8_chunking_mistakes_and_checks.py) from `docs/RAG/code` with `.venv/bin/python -B ch7_8_chunking_mistakes_and_checks.py`.

```python
from collections.abc import Callable
from dataclasses import dataclass, replace

import tiktoken


@dataclass(frozen=True)
class Span:
    revision: str
    start: int
    end: int
    body: str


def check_chunks(
    source: str,
    revision: str,
    chunks: list[Span],
    protected: tuple[int, int],
    prefix: str,
    limit: int,
    count: Callable[[str], int],
) -> str | None:
    covered_end = 0
    for chunk in sorted(chunks, key=lambda item: item.start):
        if chunk.revision != revision or not 0 <= chunk.start < chunk.end <= len(source):
            return "bad source locator"
        if chunk.body != source[chunk.start:chunk.end]:
            return "excerpt differs from the source"
        if chunk.start > covered_end:
            return "gap in source coverage"
        if count(prefix + chunk.body) > limit:
            return "rendered chunk exceeds the token cap"
        covered_end = max(covered_end, chunk.end)
    if covered_end != len(source):
        return "gap in source coverage"
    begin, end = protected
    if not any(chunk.start <= begin and end <= chunk.end for chunk in chunks):
        return "protected evidence was split"
    return None


def main() -> None:
    source = "Café carrier desk.\n\nDepot A / Weekday\nOrders close at 15:30.\n"
    revision = "handbook-r2"
    boundary = source.index("\n\n") + 2
    protected = (boundary, len(source))
    encoding = tiktoken.get_encoding("cl100k_base")

    def count(text: str) -> int:
        return len(encoding.encode_ordinary(text))

    def section(start: int, end: int) -> Span:
        return Span(revision, start, end, source[start:end])

    fixed = [section(start, min(start + 32, len(source))) for start in range(0, len(source), 32)]
    structured = [section(0, boundary), section(boundary, len(source))]
    prefix = "Alder handbook\n"
    fixed_result = check_chunks(source, revision, fixed, protected, prefix, 24, count)
    good_result = check_chunks(source, revision, structured, protected, prefix, 24, count)
    long_prefix = "Dispatch guide appendix " * 10
    long_result = check_chunks(source, revision, structured, protected, long_prefix, 24, count)

    assert fixed_result == "protected evidence was split"
    assert good_result is None
    assert long_result == "rendered chunk exceeds the token cap"
    stale = [structured[0], replace(structured[1], revision="handbook-r1")]
    assert check_chunks(source, revision, stale, protected, prefix, 24, count) == "bad source locator"
    assert check_chunks(source, revision, structured[1:], protected, prefix, 24, count) == "gap in source coverage"
    print("Blind character windows:", fixed_result)
    print("Structure-aware chunks:", good_result or "accepted")
    print("Large prefix:", long_result)


if __name__ == "__main__":
    main()
```

```text
Blind character windows: protected evidence was split
Structure-aware chunks: accepted
Large prefix: rendered chunk exceeds the token cap
```

A small regression set should also exercise documents ending exactly at the cap, empty inputs, unusually long paragraphs, code blocks, shifted layouts, and Unicode such as the “Café” in this fixture. Test one update or parser upgrade end to end. Under [Section 6.5’s versioning model](QA-6.5-document-identity-and-versioning.md), a new source revision can change the meaning of an old offset. When re-chunking, verify that obsolete chunks stop being served and surrounding context is fetched from the same revision. Before comparing quality, keep the baseline results and confirm what changed.

## Try it yourself

A revision changes the cutoff sentence from “Orders close at 15:30” to “Orders close at 16:00.” The new body happens to have the same character count as the old one. Why does storing only the old offset and a new URL fail a lineage check?

**Solution.** The same coordinates can now identify different words. The system also needs the exact revision or a stable snapshot reference and must verify that the stored body matches that source slice. Re-chunk and replace the affected entries rather than letting both versions share one ambiguous locator.

A chunk earns its place by carrying enough source evidence to answer a question and enough lineage to verify it. [Chapter 8](QA-8-metadata-schema-and-index-design.md) develops the metadata that lets search apply those decisions at query time.

## Sources

- [Chunk and vectorize with the Document Layout skill](https://learn.microsoft.com/en-us/azure/search/search-how-to-semantic-chunking), Microsoft Learn. Describes using document structure and headings to preserve passage context.
- [Evaluating Chunking Strategies for Retrieval](https://www.trychroma.com/research/evaluating-chunking), Chroma, 2024. Evaluates evidence coverage and token efficiency across different chunkers.
- [tiktoken 0.12.0](https://pypi.org/project/tiktoken/0.12.0/). Identifies the tokenizer used for the local size checks.

Verified on: 2026-12-17
