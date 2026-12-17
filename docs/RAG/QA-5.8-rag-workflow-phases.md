# 5.8 Trace indexing, retrieval, augmentation, and generation

The new weekday policy is published just before a support shift starts. An engineer inspects the document store and sees 15:30. The assistant still gives 16:00. To understand the delay, follow the data on two timelines. The handbook updates on its own schedule. Questions arrive whenever employees ask them.

## Prepare evidence before the question arrives

**Indexing** prepares the collection for search. The system takes source text, divides it into independently retrievable passages where needed, attaches metadata, and builds a searchable structure. The metadata might contain a stable source ID, version, effective interval, and permissions. For a keyword engine, indexing creates entries pointing from terms to matching passages. A vector index stores the representations used for similarity search. An **index snapshot** is a particular version of the searchable collection and the data associated with it. Alder’s support query might still read the previous snapshot while the updated one is being prepared.

**Retrieval** happens on the question path. The service interprets the scope, looks up matching candidates, and brings back authorized excerpts. **Prompt augmentation** turns those excerpts into model input, with labels and within a budget. **Generation** uses that input to produce the output. The application then validates whatever it needs to use or expose. In the ordinary fixed pipeline, indexing can run out of band, away from the question request. The query path still waits on any retrieval and generation it performs for the current question.

```text
source path: handbook -> build -> publish snapshot
                                          |
                                          v
question path: query -> retrieve -> assemble -> generate
                                      |
                                      v
                                evidence IDs
```

Consider two ways a request can see the wrong value. The index may still contain the old passage, so search returns 16:00. Or search may select the new passage ID while a separately updated document store hands the organizer the old text for that ID. Keep the searchable records, lookup metadata, and document body tied to one revision. A version-bearing trace lets the team distinguish an ingestion lag from evidence being mixed across snapshots.

## Publish a complete replacement in a local experiment

The Python 3.13 fixture reuses the retrieval, organizer, reply validator, and fixture generator linked from [Section 5.3](QA-5.3-core-rag-modules.md). Have the Pydantic dependency from [Section 2.5](QA-2.5-validating-model-outputs.md) installed in the same environment. `build_snapshot` constructs a separate copy of the source mapping and derives the index and lengths from that copy. Handle each snapshot as read-only after construction. The sample marks the two policies with separate source IDs. A request-scoped allowlist uses the version appropriate to the fixture. A live service would derive that set from the caller’s current permissions and the effective policy scope.

The function `evaluate` uses the *same* snapshot for scoring and reading the passage text. It passes the retrieved candidates through the organizer and checks the resulting reply. The script first publishes the original snapshot, then edits the upstream source. That edit does not mutate the published copy. Only after the replacement is built does the local `published` variable point at it. The output shows the old cutoff between the source update and publication, and the new cutoff after publication. This models a single-process, sequential handoff. A distributed service requires its own consistent publication and failure handling.

Run [`ch5_8_rag_workflow_phases.py`](code/ch5_8_rag_workflow_phases.py) from `docs/RAG/code` with `.venv/bin/python -B ch5_8_rag_workflow_phases.py`.

```python
from dataclasses import dataclass

from ch2_5_validating_model_outputs import validate_reply
from ch3_3_inverted_index import Postings, build_index
from ch5_1_rag_definition import QUESTION, fixture_generate
from ch5_3_core_rag_modules import organize, retrieve


@dataclass(frozen=True)
class Snapshot:
    version: str
    corpus: dict[str, str]
    index: Postings
    lengths: dict[str, int]


def build_snapshot(version: str, source: dict[str, str]) -> Snapshot:
    corpus = source.copy()
    index, lengths = build_index(corpus)
    return Snapshot(version, corpus, index, lengths)


def evaluate(snapshot: Snapshot, allowed: set[str]) -> tuple[list[str], str]:
    candidates = retrieve(snapshot.corpus, snapshot.index, snapshot.lengths, QUESTION, allowed, 2)
    prompt, included = organize(QUESTION, candidates, max_chars=160)
    reply = validate_reply(fixture_generate(prompt), set(included))
    assert reply.status == "answered"
    return included, reply.answer


def main() -> None:
    source = {"A-2026": "Depot A weekday dispatch cutoff is 16:00."}
    published = build_snapshot("index-1", source)
    source.clear()
    source["A-2026-R2"] = "Depot A weekday dispatch cutoff is 15:30."

    before_ids, before_answer = evaluate(published, {"A-2026"})
    assert before_ids == ["A-2026"] and "16:00" in before_answer
    print(f"Edited source, published {published.version}: {before_ids} {before_answer}")

    replacement = build_snapshot("index-2", source)
    published = replacement
    after_ids, after_answer = evaluate(published, {"A-2026-R2"})
    assert after_ids == ["A-2026-R2"] and "15:30" in after_answer
    print(f"Refreshed {published.version}: {after_ids} {after_answer}")


if __name__ == "__main__":
    main()
```

```text
Edited source, published index-1: ['A-2026'] The weekday cutoff is 16:00.
Refreshed index-2: ['A-2026-R2'] The weekday cutoff is 15:30.
```

When designing deployment, build and verify a compatible snapshot before exposing it. Each query should use one consistent view of passage IDs, versions, metadata, and bodies. Record the published index version, eligible or returned IDs as your logging rules permit, included prompt-source IDs, and the final citation and validation status. The history helps tell a source update that has not reached search from a stale cache or a model that ignored what it received. [Section 2.8](QA-2.8-reproducibility-and-replay.md) shows how to keep enough request information to replay that difference.

## Try it yourself

The new snapshot fails validation after indexing has started. Two application processes are serving traffic, and one already read the updated source file directly. What property should the release design preserve?

**Solution.** Keep complete, validated versions together. Publishing new source text separately from the matching index can create incompatible results. Delay the replacement until verification passes, then have requests resolve one consistent version. An access revocation may need a stricter immediate policy than a content update; enforce the current authorization decision independently of which content version can still be served.

The two paths make update and query costs concrete. [Section 5.9](QA-5.9-when-to-skip-rag.md) asks when those costs and responsibilities outweigh the value of adding retrieval.

## Sources

- [Retrieval-Augmented Generation for Large Language Models: A Survey](https://arxiv.org/abs/2312.10997), Gao et al., 2024 revision. Discusses indexing, retrieval, augmentation, and generation in common RAG architectures.
- [RAG and Generative AI](https://learn.microsoft.com/en-us/azure/search/retrieval-augmented-generation-overview), Microsoft Learn. Describes preparation of search indexes and application orchestration around them.
- [Elasticsearch: Near real-time search](https://www.elastic.co/docs/manage-data/data-store/near-real-time-search). Explains the separation between a data update and its visibility to search.

Verified on: 2026-12-17
