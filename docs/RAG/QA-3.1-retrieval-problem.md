# 3.1 What search has to find

Alder's support team can read Depot A's weekday cutoff from a known API endpoint. Now the team has several years of depot policies, holiday bulletins, and printer runbooks. An engineer asks, “Can Depot A still dispatch my order at 16:05 on a normal weekday?” The handbook contains the answer. The harder part is choosing which page to give the model.

## Decide what counts as a candidate and what counts as evidence

**Information retrieval** is the work of finding material that meets an information need. The **corpus** is the collection available to search. A **document** is one retrievable unit in that collection. It might be a whole file or a shorter, independently indexed section. Alder treats each policy excerpt or runbook section as a document with a stable ID, so a model can cite the excerpt the application actually used. That decision matters. A whole depot manual might contain the words “weekday,” “holiday,” and “cutoff” in separate sections. Indexing each policy individually keeps the scope of its evidence easier to inspect.

A **query** is the text or other structured input sent to the search system. It represents an **information need**, the thing the engineer is trying to learn. The full support question and the shortened query “Depot A weekday dispatch cutoff” express substantially the same need. They can still produce different search results. **Relevance** is how useful a document is for meeting that need. The current Depot A weekday policy is relevant for a weekday order received at 16:05. Last year's Depot A policy is about the same topic but cannot authorize dispatch today. Last year's policy might become relevant to a question about a shipment from that year.

| Document ID | Excerpt | For the current weekday question |
|---|---|---|
| A-2026 | Depot A weekday dispatch cutoff is 16:00. | Applicable policy |
| A-2025 | Depot A weekday dispatch cutoff is 18:00. Superseded. | Same wording and wrong version |
| A-HOL | Depot A holiday dispatch cutoff is 13:00. | Different day type |
| B-2026 | Depot B weekday dispatch cutoff is 17:00. | Different depot |

A **candidate** is a document the search system considers for return. A **ranking** orders candidates so the most useful are expected near the top, usually by a computed **score**. The result list and the team's judgment of relevance are two different pieces of information. A system could give `A-2025` the highest score because it shares exactly the query's terms. A human can still label it irrelevant based on the policy version.

## Start with a literal scan

The first attempt lowercases the query and each excerpt with `casefold()`, Python's Unicode-aware comparison transformation. It checks whether the entire query appears as a contiguous string anywhere inside each excerpt. In `literal_hits`, the list comprehension visits each pair of document ID and text and keeps the IDs whose body contains that string. It returns the input order. That makes it easy to see why the apparent first result might simply be the oldest inserted record.

Use Python 3.13 with no external packages. `CORPUS` contains eight short fictional documents and will be reused by later sections. The current weekday question has one judged relevant document for this fixture, `A-2026`. The code uses the short query and a natural paraphrase. It also tests what happens when all matching candidates are filtered through the known relevant set, a stand-in for comparing search output with human judgments. The retriever itself does not get to consult that set.

Run [`ch3_1_retrieval_problem.py`](code/ch3_1_retrieval_problem.py) from `docs/RAG/code` with `.venv/bin/python -B ch3_1_retrieval_problem.py`.

```python
CORPUS = {
    "A-2025": "Depot A weekday dispatch cutoff is 18:00. Superseded.",
    "A-2026": "Depot A weekday dispatch cutoff is 16:00.",
    "A-HOL": "Depot A holiday dispatch cutoff is 13:00.",
    "B-2026": "Depot B weekday dispatch cutoff is 17:00.",
    "CARRIER": "Carrier dispatch pickup is at 17:00.",
    "PRINT-4021": "E-4021: label printer offline. Clear the print queue and reconnect.",
    "PRINT-4021-CHECK": "If E-4021 stays after reconnecting, check the printer power.",
    "PRINT-4022": "E-4022: label printer paper jam. Clear the jam and reload paper.",
}


def literal_hits(query: str, corpus: dict[str, str]) -> list[str]:
    needle = query.strip().casefold()
    if not needle:
        return []
    return [doc_id for doc_id, text in corpus.items() if needle in text.casefold()]


def main() -> None:
    current_weekday_relevant = {"A-2026"}
    short = literal_hits("Depot A weekday dispatch cutoff", CORPUS)
    paraphrase = literal_hits("When is the last pickup at Depot A on a weekday?", CORPUS)
    supported = [doc_id for doc_id in short if doc_id in current_weekday_relevant]

    assert short == ["A-2025", "A-2026"]
    assert paraphrase == []
    assert supported == ["A-2026"]
    assert literal_hits(" ", CORPUS) == []
    print("Literal shortlist:", short)
    print("Relevant hits:", supported)
    print("Paraphrase hits:", paraphrase)


if __name__ == "__main__":
    main()
```

```text
Literal shortlist: ['A-2025', 'A-2026']
Relevant hits: ['A-2026']
Paraphrase hits: []
```

The short query matches two records, yet only one resolves the actual ticket. The paraphrase matches none, although the corpus still contains the evidence. A line-by-line scan also repeats the comparison for every document whenever the query changes. Those are two distinct reasons to improve search: it needs a better representation of the text and a faster way to find its occurrences.

## Try it yourself

An engineer asks, “What was Depot A's weekday cutoff under the 2025 policy?” The literal hits for the short query stay the same. Which relevance label changes, and what other input could help the search system?

**Solution.** For this question, `A-2025` is the applicable policy and `A-2026` answers a different time period. Add the effective year or date to the request and use the policy's version metadata. A matching word can point toward a candidate. The time window determines whether that particular passage can support the answer.

[Section 3.2](QA-3.2-tokenization-and-normalization.md) begins by deciding what pieces of the handbook and the query can be compared.

## Sources

- [Introduction to Information Retrieval, Chapter 1](https://nlp.stanford.edu/IR-book/pdf/irbookonlinereading.pdf#page=38), Manning, Raghavan, and Schütze, online edition 2009. Introduces the collection, information need, query, and the reason to move beyond text scanning.
- [Text REtrieval Conference: English Relevance Judgments](https://trec.nist.gov/data/reljudge_eng.html), NIST. Connects relevance labels to whether documents help answer a search topic.

Verified on: 2026-12-16
