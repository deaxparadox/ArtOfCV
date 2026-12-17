# 6.7 Why errors in the corpus survive good retrieval

Alder’s retrieval dashboard says the weekday policy is ranked first. The assistant still treats the cutoff as though it applies every day. The engineer follows the citation and sees the correct row in the PDF. At that point it is tempting to blame the model. But the indexed passage says only “Depot A dispatch cutoff is 15:30.” The weekday label disappeared when the table was converted to text. Every downstream component received less evidence than the source contained.

## Inspect the earliest point where the fact disappeared

A **grounded passage** needs the fact and the conditions that make it applicable. In this case that means the depot, weekday scope, and exact time. A retrieval service can return the right source ID and still deliver insufficient evidence. The ID tells you where to investigate. It cannot stand in for the missing clause. Keyword ranking or an embedding change may find more candidates, but the only authoritative weekday label here was removed before indexing. If the system needs that evidence, repair the transformation or supply another authorized source that preserves it.

Follow the ticket through the artifacts. Check the source PDF and revision first. Next check the extracted rows and the cleaned record. Confirm which snapshot contains the passage and which permissions and scope accompany it. Inspect the actual returned record and finally the excerpts supplied to the model. A source that never made it into the corpus is a coverage failure. A passage present in the index and missing from the shortlist is a retrieval failure. A correct shortlist with evidence missing from the prompt suggests packing, as in [Section 5.3](QA-5.3-core-rag-modules.md). If the model receives the complete policy and broadens “weekday” to “every day,” evaluate generation separately.

Engineering case studies report missing content as one source of RAG failure, alongside failures in later stages. It can be a dominant cause when ingestion is immature because one damaged source transformation can affect every query depending on it. The distribution of failures varies by application. To claim that ingestion dominates Alder’s actual workload, the team would have to label and count failures across representative cases. The experiment below demonstrates the mechanism on one query.

## Compare the same query against two representations

Use Python 3.13, the PyMuPDF fixture and setup from [Section 6.3](QA-6.3-document-parsing.md), and the BM25 and top-k functions from [Sections 3.5](QA-3.5-bm25.md) and [3.7](QA-3.7-ranked-retrieval-and-top-k.md). The code reads the same simulated table into two corpora using the same document IDs. One renders each row with its scope. In the other, an intentionally faulty conversion removes “weekday” from the passage while keeping the document ID and value. Both runs use the same query and ranking configuration. The fixture’s index has no separate day-type metadata, so relevance has to be established from the delivered passage. No model is involved.

The function `render_rows` turns each cell tuple into one sentence with its day type. In the faulty case, the test changes just the weekday record after rendering. `search` builds an index, scores the query, and takes the top result. The fixture prints two checks. The **ID hit** asks whether the expected source is present at rank 1. The **evidence hit** also requires that the expected complete clause survived. The second check uses exact text equality because this fixture controls the rendering and the target clause. A live evaluation may require field-based or human judgments. [Section 3.6](QA-3.6-precision-and-recall.md) explains why the definition of relevance matters for retrieval measurements.

Run [`ch6_7_debugging_ingestion_failures.py`](code/ch6_7_debugging_ingestion_failures.py) from `docs/RAG/code` with `.venv/bin/python -B ch6_7_debugging_ingestion_failures.py`.

```python
import pymupdf

from ch3_3_inverted_index import build_index
from ch3_5_bm25 import bm25
from ch3_7_ranked_retrieval_and_top_k import top_k
from ch6_3_document_parsing import add_handbook_pages, read_grid


GOLD_ID = "A-WEEKDAY"
GOLD_TEXT = "Depot A weekday dispatch cutoff is 15:30."
QUESTION = "Depot A weekday dispatch cutoff"


def render_rows(rows: list[tuple[str, ...]]) -> dict[str, str]:
    return {
        f"A-{day.upper()}": f"{depot} {day.lower()} dispatch cutoff is {cutoff}."
        for depot, day, cutoff in rows[1:]
    }


def search(corpus: dict[str, str], depth: int) -> list[tuple[str, str]]:
    index, lengths = build_index(corpus)
    ranked = top_k(bm25(index, lengths, QUESTION), depth)
    return [(source_id, corpus[source_id]) for source_id, _ in ranked]


def check(hits: list[tuple[str, str]]) -> tuple[bool, bool]:
    id_hit = any(source_id == GOLD_ID for source_id, _ in hits)
    evidence_hit = (GOLD_ID, GOLD_TEXT) in hits
    return id_hit, evidence_hit


def main() -> None:
    with pymupdf.open() as handbook:
        add_handbook_pages(handbook)
        complete = render_rows(read_grid(handbook[1]))

    lossy = {**complete, GOLD_ID: complete[GOLD_ID].replace(" weekday", "", 1)}
    assert check(search(lossy, 1)) == (True, False)
    assert check(search(lossy, 2)) == (True, False)
    assert check(search(complete, 1)) == (True, True)
    for label, corpus in [("Lost scope", lossy), ("Preserved scope", complete)]:
        hits = search(corpus, 1)
        id_hit, evidence_hit = check(hits)
        print(f"{label}: {hits[0][0]}, ID hit={id_hit}, evidence hit={evidence_hit}")
        print(f"  {hits[0][1]}")


if __name__ == "__main__":
    main()
```

```text
Lost scope: A-WEEKDAY, ID hit=True, evidence hit=False
  Depot A dispatch cutoff is 15:30.
Preserved scope: A-WEEKDAY, ID hit=True, evidence hit=True
  Depot A weekday dispatch cutoff is 15:30.
```

Both representations return `A-WEEKDAY`. Only the result from the repaired conversion still carries the clause that can justify a weekday answer. Showing two results in the lossy case adds a correctly labeled holiday rule. It does not restore the missing weekday label. A dashboard that only counts document IDs could report equal quality between the two versions.

## Use the regression to improve ingestion

Add this table to a representative fixture set for future parser and cleaning releases. Track fetched and parsed record counts, removals, quarantine reasons, and critical-field preservation by source type. Then pair those metrics with search checks using labeled ticket questions. A parser might succeed on ordinary paragraphs and still lose row scope. Back up or retain a traceable copy of authorized original sources so that an extraction fix can rebuild the affected artifacts, including any embeddings, without guessing what used to be on the page. Publish a consistent replacement snapshot and check both the new results and the absence of stale passages.

## Try it yourself

The retrieved passage has the correct label and the time, but the prompt drops two sentences to fit the model’s input. It includes only “15:30.” Which regression belongs in ingestion, and which belongs later?

**Solution.** Preserve the parser test that proves the original row becomes a complete passage. Add another test at the prompt stage to show that the selected passage retains the depot and weekday scope. The evidence was available to retrieval. The lost scope in this run belongs to prompt assembly or budgeting.

A search index can find only what the ingestion pipeline preserved. A useful passage keeps the fact tied to its scope, its source, and its version. [Chapter 7](QA-7-chunking.md) starts from those parsed records and asks how much of each one should travel together into search.

## Sources

- [Seven Failure Points When Engineering a Retrieval Augmented Generation System](https://arxiv.org/abs/2401.05856), Barnett et al., 2024. Reports missing content and other pipeline failures across engineering cases.
- [Retrieval-Augmented Generation for Large Language Models: A Survey](https://arxiv.org/abs/2312.10997), Gao et al., 2024 revision. Discusses indexing quality and retrieval failures in RAG workflows.
- [PyMuPDF: Text recipes](https://pymupdf.readthedocs.io/en/latest/recipes-text.html). Describes the reading-order and table-extraction problems used in the local experiment.

Verified on: 2026-12-17
