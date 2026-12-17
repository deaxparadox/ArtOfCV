# 7.4 Recover the company, period, and scope a chunk lost

Alder and its logistics partner Birch both keep dispatch policies in the same authorized library. In the source, the heading says “Alder • FY2026 Q4 • Depot A.” A paragraph underneath says “Weekday dispatch cutoff is 15:30.” Birch uses the same wording with a different time. Once search indexes the bodies alone, a question about Alder’s Q4 cutoff can match both equally well. The number survived, but the words that tell a reader whose rule it is and when it applies were left behind.

## Separate three ways the scope can survive

A **section path** records a document’s nested headings, for example `Dispatch handbook / Alder / FY2026 Q4 / Depot A`. The parser can attach that path to each child chunk. It makes a short block understandable without asking the retriever to carry an entire chapter. For a structured filter, store company, depot, and the policy interval in separate metadata fields derived from the source. The same path can also be included in searchable text so company and period affect scoring. Filtering controls which documents are eligible. Text in an embedding or a keyword score only affects their rank.

The time display still follows the source. “Q4” might mean a fiscal quarter with organization-specific start and end dates. Preserve the explicit period and the applicable revision when available instead of inferring a calendar year. [Section 6.5](QA-6.5-document-identity-and-versioning.md) distinguishes effective intervals from fetch time. At the answer boundary, supply verified headings alongside the body, or retrieve the authorized larger section so the model actually sees the scope. A field that helps the index filter cannot support the generated claim if the interface discards it before prompting.

## Compare the same bodies with and without their headings

Use Python 3.13 and the BM25 index, scorer, and top-k selector from [Sections 3.3](QA-3.3-inverted-index.md), [3.5](QA-3.5-bm25.md), and [3.7](QA-3.7-ranked-retrieval-and-top-k.md). In the fixture, the query asks for “Alder Q4 weekday dispatch cutoff.” The raw bodies share the same matching terms. The example’s deterministic ID ordering breaks the tie in favor of Birch. That is a property of the chosen IDs, not a judgment about which company governs the answer.

The dataclass `Passage` stores a chunk’s ID, a path supplied by the parser, and its text. `with_scope` joins the path into the text used for search. The two BM25 runs build indexes with the same records and each run uses the same query and result depth. With the headings available, “Alder” becomes a distinguishing term. The example also renders a source excerpt from the selected record. That passes the verified path and body together rather than implying that the retrieved sentence alone names the company and period.

Run [`ch7_4_lost_chunk_context.py`](code/ch7_4_lost_chunk_context.py) from `docs/RAG/code` with `.venv/bin/python -B ch7_4_lost_chunk_context.py`.

```python
from dataclasses import dataclass

from ch3_3_inverted_index import build_index
from ch3_5_bm25 import bm25
from ch3_7_ranked_retrieval_and_top_k import top_k


@dataclass(frozen=True)
class Passage:
    chunk_id: str
    section_path: tuple[str, ...]
    body: str

    def with_scope(self) -> str:
        return " / ".join(self.section_path) + "\n" + self.body


def rank(corpus: dict[str, str], query: str) -> list[tuple[str, float]]:
    index, lengths = build_index(corpus)
    return top_k(bm25(index, lengths, query), len(corpus))


def main() -> None:
    passages = [
        Passage("00-birch", ("Dispatch handbook", "Birch", "FY2026 Q4", "Depot B"),
                "Weekday dispatch cutoff is 13:00."),
        Passage("10-alder", ("Dispatch handbook", "Alder", "FY2026 Q4", "Depot A"),
                "Weekday dispatch cutoff is 15:30."),
    ]
    query = "Alder Q4 weekday dispatch cutoff"
    bodies = {passage.chunk_id: passage.body for passage in passages}
    with_headings = {passage.chunk_id: passage.with_scope() for passage in passages}
    raw = rank(bodies, query)
    scoped = rank(with_headings, query)

    assert raw[0][1] == raw[1][1]
    assert raw[0][0] == "00-birch" and scoped[0][0] == "10-alder"
    assert scoped[0][1] > scoped[1][1]
    print("Body-only rank:", [chunk_id for chunk_id, _ in raw])
    print("Scope-aware rank:", [chunk_id for chunk_id, _ in scoped])
    print("Evidence for generation:")
    print(with_headings[scoped[0][0]])


if __name__ == "__main__":
    main()
```

```text
Body-only rank: ['00-birch', '10-alder']
Scope-aware rank: ['10-alder', '00-birch']
Evidence for generation:
Dispatch handbook / Alder / FY2026 Q4 / Depot A
Weekday dispatch cutoff is 15:30.
```

This fixture deliberately compares text ranking across two eligible sources. If the application has identified Alder as the required organization, a structured filter gives a stronger guarantee than hoping the title wins. If the question says “our cutoff,” the service may need authenticated context to resolve whose rule applies. If it cannot resolve that context, ask a clarification. Repeating headings everywhere does not solve an ambiguous request.

## Decide when to fetch the larger parent

An enclosing section supplies context that cannot always be fit into a short title. Suppose the exception applies to “these shipments,” meaning a list of contracted carriers from earlier in the section. The child is searchable and compact, but the parent contains the referent. A child-to-parent link permits the application to fetch the larger section after the hit. Check permissions and effective version again for the returned text, and deduplicate parents when several children point to the same section. A parent can bring helpful scope and duplicate or unrelated detail. Apply the final prompt budget to what you actually send.

## Try it yourself

A query asks about Alder’s current cutoff. The highest-scoring passage has “Alder Q4” in its title. What must the service still know to decide whether it applies?

**Solution.** The service needs the affected depot, day type, and the policy’s effective interval for the day in question. The quarter label helps identify the record but does not establish effective scope by itself. Verify those facts and carry them into the supplied evidence.

[Section 7.5](QA-7.5-chunk-enrichment.md) extends verified heading context with search-specific summaries and contextual prefixes.

## Sources

- [Contextual Retrieval](https://www.anthropic.com/research/contextual-retrieval), Anthropic, September 2024. Illustrates why an isolated chunk can lose its company or reporting period.
- [LlamaIndex: Node parser modules](https://developers.llamaindex.ai/python/framework/module_guides/loading/node_parsers/modules/). Documents parent-child and sentence-window relationships in parsed data.
- [W3C PROV Data Model](https://www.w3.org/TR/prov-dm/), 2013. Provides a model for source and derivation relationships relevant to passage provenance.

Verified on: 2026-12-17
