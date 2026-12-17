# 8.3 Decide eligibility, rank the evidence, and build a citation

A support agent searches “weekday order cutoff.” In a quick test, the retriever gives a supervisor briefing 0.99, a dispatch note 0.90, and the official handbook 0.78. The briefing is restricted to supervisors. The other two are available to the agent. The decimal values are illustrative relevance scores, with higher values preferred.

Chapter 3’s [top-k example](QA-3.7-ranked-retrieval-and-top-k.md) keeps the best eligible results. Here `k = 1`. If we take the first result from the complete list and then discard it, we return an empty result even though two usable records exist. Overfetching, meaning asking for more candidates than we intend to show, can help with an occasional missing result. A fixed overfetch limit can still be filled entirely with ineligible records. Eligibility needs to shape retrieval, and every result needs to remain authorized through the point of use.

## 8.3 Give each field a job at query time

A **filter** is a yes-or-no rule for admitting a candidate. An authenticated identity and current access policy establish which groups the user can see. The selected depot and effective instant set policy scope. For an explicit request about last June, the instant changes and an archived revision can become eligible. Similarly, language might be a filter when a caller requests English-only documents or a preference when relevant French documents are acceptable.

**Ranking metadata** changes the order among eligible candidates. Alder can add an authority bonus for official policy to favor it over an unofficial summary when both answer the question. Adding 0.15 to 0.78 gives 0.93, enough to overtake 0.90. The time-sensitive word “current” belongs in an applicability check. Adding a bonus to in-force records would still allow a highly scored obsolete policy to win. Tune softer preferences on evaluated queries. A constant bonus designed for these toy scores may dominate real scores from a different retriever.

**Display metadata** helps the reader identify and verify the selected passage. The citation needs the revision and locator from [Section 8.2](QA-8.2-chunk-lineage.md). The display may include a heading and owning team. Fields can serve several jobs: the document type can restrict an explicit “official policies only” search, provide a gentle authority boost in a broader search, and appear beside the title. Select display fields after authorization and return only what the application needs. A restricted title or source path can itself be sensitive.

```text
verified groups + policy scope -> eligible records
eligible records + relevance  -> order and take k
selected records + lineage    -> authorized citations
```

## 8.3 Trace the candidate set

The following Python 3.13 example uses precomputed scores and one required group per record. A real identity layer supplies the caller’s groups, and a real query supplies or derives its scope. The fixture uses single-tenant data and a precomputed current flag, so the example can focus on the stage at which each decision happens.

Start with an empty `eligible` list. The 0.99 briefing fails the group test. The record marked out of date fails the current test even though its score is high. The Depot B record fails the depot test. Only the 0.90 note and 0.78 handbook enter the list; their adjusted scores become 0.90 and 0.93. Finally the sort key uses a negative score for descending order and the chunk ID for a deterministic tie break. The function returns candidates to the trusted application. The presentation selects just the fields needed for the example.

Run [`ch8_3_filter_display_and_ranking_metadata.py`](code/ch8_3_filter_display_and_ranking_metadata.py) from `docs/RAG/code` with `.venv/bin/python -B ch8_3_filter_display_and_ranking_metadata.py`.

```python
from dataclasses import dataclass


@dataclass(frozen=True)
class Candidate:
    chunk_id: str
    title: str
    revision: str
    page: int
    required_group: str
    depot: str
    current: bool
    official: bool
    relevance: float


def rank(
    candidates: list[Candidate], groups: set[str], depot: str
) -> list[tuple[float, Candidate]]:
    eligible = []
    for candidate in candidates:
        if candidate.required_group not in groups:
            continue
        if candidate.depot != depot or not candidate.current:
            continue
        score = candidate.relevance
        if candidate.official:
            score += 0.15
        eligible.append((score, candidate))
    return sorted(eligible, key=lambda item: (-item[0], item[1].chunk_id))


if __name__ == "__main__":
    candidates = [
        Candidate("brief", "Supervisor briefing", "r2", 1,
                  "supervisor", "depot-a", True, False, 0.99),
        Candidate("old", "Dispatch Handbook", "r1", 2,
                  "dispatch", "depot-a", False, True, 0.98),
        Candidate("b", "Depot B Handbook", "r2", 4,
                  "dispatch", "depot-b", True, True, 0.97),
        Candidate("note", "Dispatch note", "r2", 1,
                  "dispatch", "depot-a", True, False, 0.90),
        Candidate("policy", "Dispatch Handbook", "r2", 4,
                  "dispatch", "depot-a", True, True, 0.78),
    ]
    ranked = rank(candidates, {"dispatch"}, "depot-a")
    assert [row.chunk_id for _, row in ranked] == ["policy", "note"]
    assert rank(candidates, set(), "depot-a") == []
    print("Eligible in rank order:", ", ".join(row.chunk_id for _, row in ranked))
    score, winner = ranked[0]
    print(f"{winner.title}, {winner.revision}, p. {winner.page} ({score:.2f})")
```

```text
Eligible in rank order: policy, note
Dispatch Handbook, r2, p. 4 (0.93)
```

## Try it yourself

Product asks to “prefer official policy but return a dispatch note when it is the only source.” What happens if you implement the request with a document-type filter? What happens if an explicit “policies only” request uses a bonus instead?

**Solution.** The filter excludes the fallback note even when nothing else matches. The bonus permits a note when the user has explicitly excluded it. A requirement for membership in the candidate set and a preference among its members make different promises.

These decisions become database predicates and sort keys as query traffic grows. [Section 8.4](QA-8.4-designing-for-access-patterns.md) starts with the questions Alder receives and uses them to choose an index.

## Sources

- [Query DSL overview: Query and filter context](https://www.elastic.co/docs/explore-analyze/query-filter/languages/querydsl#query-filter-context), Elastic. Distinguishes eligibility conditions from clauses that compute relevance.
- [Sorting Techniques](https://docs.python.org/3.13/howto/sorting.html), Python 3.13. Explains key functions and multi-field tuple ordering.

Verified on: 2026-12-17
