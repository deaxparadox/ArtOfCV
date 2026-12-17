# 7.5 Add retrieval context while keeping the original evidence

Alder’s weekday passage answers when orders close, but warehouse staff ask for the “intake deadline.” The words do not appear in the passage or its section title. [Section 7.4](QA-7.4-lost-chunk-context.md) recovered known headings; this time the source uses different phrasing. Alder can add a retrieval-only annotation that explains what the passage covers while preserving the original text for answering and citation.

## Add the smallest context that solves the mismatch

**Chunk enrichment** attaches information to a chunk so search can find it or the application can use it correctly. A title or section path carries known scope at little inference cost. A summary can compress a longer section for routing or parent-level search. A short **contextual prefix** says what a particular chunk refers to within the larger source. For example, “Intake deadline for Depot A’s weekday dispatch” expresses the intended search meaning without needing to replace the approved cutoff sentence.

Anthropic’s published **Contextual Retrieval** technique generates a short chunk-specific context from the larger document and prepends it for both embedding and BM25 indexing. That lets the additional words help both vector and lexical retrieval. Chapter 18 develops the technique in full. For a small handbook, start by testing verified titles and labels. They may already solve the mismatch. If annotations are generated, evaluate the additional retrieval gains against generation costs, versioning, and errors in the new text. A summary useful for finding a clause can still simplify away an exception. A generated prefix can introduce facts the source never stated.

```text
original chunk + retrieval annotation -> searchable text
original chunk + verified source path -> answer evidence
```

Store the retrieval representation separately from the evidence text. Record which source revision, enrichment method, and configuration produced it. When a policy changes, update both the searchable representation and the evidence so search does not rank today’s text using yesterday’s terms. Keep generated annotations within the document’s access scope. An annotation can contain sensitive details derived from the full document even if the selected short excerpt does not repeat them.

## Try one extra phrase without changing the cited passage

Use Python 3.13 and the `Passage` record from [Section 7.4](QA-7.4-lost-chunk-context.md), together with the Chapter 3 keyword index and BM25 functions. The fixture provides an annotation by hand. It makes no model call and does not reproduce the Anthropic evaluation. The two available excerpts describe a weekday dispatch policy and a carrier pickup. Neither body nor title contains “intake deadline.” The first search has no hits. `searchable_text` attaches those terms to the weekday record without changing the record itself.

The second search rebuilds the same index with one changed searchable representation. It finds the weekday chunk. In the generation preparation step, use the returned ID to look up the original `Passage`. `with_scope()` combines the actual heading path and the original sentence. The fixture also tries a deliberately incorrect annotation with a time of 18:00 and shows that it stays out of the constructed evidence. That separation protects what can be cited. A bad ranking annotation can still send the wrong source to the model and needs its own evaluation.

Run [`ch7_5_chunk_enrichment.py`](code/ch7_5_chunk_enrichment.py) from `docs/RAG/code` with `.venv/bin/python -B ch7_5_chunk_enrichment.py`.

```python
from ch3_3_inverted_index import build_index
from ch3_5_bm25 import bm25
from ch3_7_ranked_retrieval_and_top_k import top_k
from ch7_4_lost_chunk_context import Passage


def searchable_text(passage: Passage, context: str = "") -> str:
    source = passage.with_scope()
    return f"{context}\n{source}" if context else source


def search(text_by_id: dict[str, str], query: str) -> list[str]:
    index, lengths = build_index(text_by_id)
    return [chunk_id for chunk_id, _ in top_k(bm25(index, lengths, query), 2)]


def main() -> None:
    weekday = Passage(
        "A-weekday", ("Alder", "Depot A", "Weekday dispatch"),
        "Orders received before 15:30 qualify for same-day dispatch.",
    )
    carrier = Passage("carrier", ("Alder", "Carrier desk"), "Carrier pickup ends at 17:00.")
    passages = {record.chunk_id: record for record in (weekday, carrier)}
    plain = {chunk_id: searchable_text(passage) for chunk_id, passage in passages.items()}
    enriched = {
        **plain,
        weekday.chunk_id: searchable_text(
            weekday, "Intake deadline for Depot A weekday dispatch orders."
        ),
    }

    before = search(plain, "intake deadline")
    after = search(enriched, "intake deadline")
    assert before == [] and after == ["A-weekday"]
    evidence = passages[after[0]].with_scope()
    incorrect_index_text = searchable_text(weekday, "Intake deadline: 18:00.")
    assert "18:00" in incorrect_index_text and "18:00" not in evidence
    assert "15:30" in evidence
    print("Before enrichment:", before)
    print("After enrichment:", after)
    print("Evidence for generation:")
    print(evidence)


if __name__ == "__main__":
    main()
```

```text
Before enrichment: []
After enrichment: ['A-weekday']
Evidence for generation:
Alder / Depot A / Weekday dispatch
Orders received before 15:30 qualify for same-day dispatch.
```

## Try it yourself

A generated summary of a holiday bulletin says “the standard cutoff is 15:30.” The bulletin itself says the ordinary rule does not apply that day. Should Alder replace the evidence excerpt with the summary to save tokens?

**Solution.** Keep the source clause that describes the holiday scope. The summary can help route the search only if it is checked and useful for that task. Evaluate whether it brings in the wrong candidates, and use the verified scope and original text to support the answer. If replacing long excerpts with summaries is necessary, test claim support against the original sources.

Enrichment can attach labels to a passage. [Section 7.6](QA-7.6-chunking-structured-sources.md) examines source formats where the labels, timestamps, or code boundaries are part of the evidence itself.

## Sources

- [Contextual Retrieval](https://www.anthropic.com/research/contextual-retrieval), Anthropic, September 2024. Explains document-derived retrieval prefixes for embeddings and BM25.
- [Chunk and vectorize with the Document Layout skill](https://learn.microsoft.com/en-us/azure/search/search-how-to-semantic-chunking), Microsoft Learn. Describes retaining headings with structurally organized chunks.
- [Enabling Large Language Models to Generate Text with Citations](https://aclanthology.org/2023.emnlp-main.398/), Gao et al., 2023. Studies the distinction between text generation and supporting sources.

Verified on: 2026-12-17
