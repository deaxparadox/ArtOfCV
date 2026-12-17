# 7.6 Chunk tables, code, slides, transcripts, and conversations

The support crew now searches the cutoff table, the Python function used by the dispatch service, and a training recording. Three results all contain “15:30.” In the table, the number belongs to a particular row. In code, the comparison operator tells whether an order at exactly 15:30 qualifies. In the recording, the speaker first says 15:30 and then clarifies that she means weekdays. A chunk should preserve the relationships that let a reader interpret the evidence.

## Respect what connects the pieces

For a table, a value needs its field name and identity. Put the column headings into each searchable row or row group. Keep a table title, section path, units, and applicable footnotes where they govern the value. Preserve source coordinates or row IDs for citations. A short lookup can match one row. A comparison can fetch adjacent rows or the parent table. If the “Holiday” label is inherited from a merged cell, resolve that association during parsing before chunking, as in [Section 6.3](QA-6.3-document-parsing.md). Duplicating an unlabeled value cannot recover the missing relationship.

In code, the unit might be a function, class, or a logical block within a larger symbol. Keep its file path, revision, and line range. A **decorator** is a Python expression written above a definition that can change behavior when the definition is evaluated. Keeping the body and losing a relevant decorator may make the retrieved code misleading. Imports, a parent class, and neighboring helpers may also matter. Link to those locations when they are needed instead of treating every retrieved function as executable on its own. Exact names and paths still benefit from the lexical route in [Section 3.8](QA-3.8-lexical-strengths-and-blind-spots.md).

| Format | Searchable unit | Context that must travel with it |
|---|---|---|
| Table | Labeled row or consecutive row group | Headers, row identity, units, footnote and table references |
| Code | A symbol or a syntactic block | Path, revision, line range, qualifiers, and relevant dependency references |
| Slides | Slide or coherent slide group | Deck and slide IDs, heading hierarchy, speaker notes if authorized, and links to figures |
| Transcript | Topic segment or timed group of cues | Start and end time, speakers, and a link to the source media |
| Chat or support conversation | Related turns or a thread segment | Speaker roles, time order, thread ID, and the referenced question or earlier message |

In a slide deck, a chart can carry the policy while the only text is a title. Keep the link to the visual and the slide position. In a transcript, a **cue** is a timed text segment, as in WebVTT captions. Adjacent cues may form one sentence, and a clarification can arrive in the following turn. Keep timing and speaker labels for the cited segment and avoid spanning unrelated topics. In conversation data, “Yes, that still applies” needs the message it answers. Group related turns using thread and reply metadata instead of relying on consecutive chat timestamps. Derive chunks and expansions from material the same user is permitted to see.

## Preserve table labels and Python definition boundaries

Use Python 3.13 and the PyMuPDF fixture from [Section 6.3](QA-6.3-document-parsing.md). It returns the header and ordinary rows from the PDF table. `row_chunks` pairs each body value with its corresponding header. `zip(..., strict=True)` raises if a row does not have the same number of cells as the header, avoiding silent column loss.

For the code fixture, Python’s `ast.parse` produces an **abstract syntax tree**, a representation of the program’s structure, without executing the code. The demonstration loops through the module’s top-level nodes and selects synchronous and asynchronous function definitions. A node identifies where its definition and body end. The start line is the earliest of the definition and its decorators. Line numbers start at 1, so slicing the list from `start - 1` through `end` includes the exact source lines from start to end. This example keeps only top-level functions and labels them by line range. An ingestion system would also attach path and revision and handle classes, oversized symbols, and files whose syntax cannot be parsed.

Run [`ch7_6_chunking_structured_sources.py`](code/ch7_6_chunking_structured_sources.py) from `docs/RAG/code` with `.venv/bin/python -B ch7_6_chunking_structured_sources.py`.

```python
import ast

import pymupdf

from ch6_3_document_parsing import add_handbook_pages, read_grid


CODE = """from functools import cache

@cache
def weekday_cutoff():
    return "15:30"

async def fetch_bulletin():
    return "holiday"
"""


def row_chunks(rows: list[tuple[str, ...]]) -> list[str]:
    headers, *body = rows
    return [
        " | ".join(f"{column}: {value}" for column, value in zip(headers, row, strict=True))
        for row in body
    ]


def function_chunks(source: str) -> list[tuple[str, int, int, str]]:
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    chunks = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            start = min([node.lineno, *(decorator.lineno for decorator in node.decorator_list)])
            end = node.end_lineno
            if end is None:
                raise ValueError("Function is missing its end line")
            body = "".join(lines[start - 1:end])
            chunks.append((node.name, start, end, body))
    return chunks


def main() -> None:
    with pymupdf.open() as handbook:
        add_handbook_pages(handbook)
        table_chunks = row_chunks(read_grid(handbook[1]))
    assert table_chunks[0] == "Depot: Depot A | Day type: Weekday | Cutoff: 15:30"
    assert table_chunks[1].endswith("Day type: Holiday | Cutoff: 13:00")

    functions = function_chunks(CODE)
    assert [item[:3] for item in functions] == [
        ("weekday_cutoff", 3, 5), ("fetch_bulletin", 7, 8),
    ]
    assert functions[0][3].startswith("@cache")
    print("Weekday row:", table_chunks[0])
    print("Holiday row:", table_chunks[1])
    for name, start, end, body in functions:
        ast.parse(body)
        print(f"{name}: lines {start}-{end}, first line={body.splitlines()[0]!r}")


if __name__ == "__main__":
    main()
```

```text
Weekday row: Depot: Depot A | Day type: Weekday | Cutoff: 15:30
Holiday row: Depot: Depot A | Day type: Holiday | Cutoff: 13:00
weekday_cutoff: lines 3-5, first line='@cache'
fetch_bulletin: lines 7-8, first line='async def fetch_bulletin():'
```

## Try it yourself

A transcript ends one cue with “15:30 for most orders.” The next cue starts with “that’s weekdays only.” What would you return for a weekday cutoff lookup?

**Solution.** Group the two cues if they form one coherent turn, or retrieve one cue and expand to the authorized adjacent clarification. Preserve both cue times and speakers for citation. The model needs the qualification even though the first cue already contains the answer-shaped time.

[Section 7.7](QA-7.7-measuring-chunking-quality.md) compares chunking choices by asking how much evidence the retriever actually returns and how much input it spends to return it.

## Sources

- [PyMuPDF: Text recipes](https://pymupdf.readthedocs.io/en/latest/recipes-text.html). Discusses reading order, table extraction, and positional text.
- [Python 3.13: Abstract Syntax Trees](https://docs.python.org/3.13/library/ast.html). Documents function nodes, decorator lists, and source locations.
- [WebVTT: The Web Video Text Tracks Format](https://www.w3.org/TR/2026/CRD-webvtt1-20260520/), W3C Candidate Recommendation Draft, May 2026. Defines time-aligned cues for audio and video.
- [Slack: conversations.replies](https://docs.slack.dev/reference/methods/conversations.replies/). Documents obtaining thread replies and their source identifiers.

Verified on: 2026-12-17
