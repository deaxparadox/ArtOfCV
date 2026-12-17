# 5.3 Retriever, evidence organizer, and generator

Alder has a search result for the dispatch question and a model client that can generate an answer. An early implementation passes the single best result straight to the model. When someone lengthens the support thread, a later version retrieves the right passage but leaves it out of the request to make room. Both versions can produce the same bad answer. To fix the right one, expose the boundary between finding evidence and sending it.

## Decide what each stage controls

The **retriever** selects candidate passages for a search query. It can use the keyword engine from [Chapter 3](QA-3-information-retrieval-basics.md) or the vector comparison from [Chapter 4](QA-4-embeddings-and-vector-space.md). Its output should identify passages and carry metadata needed for the next decision. Alder must know which documents the employee can access and which policies are applicable. Where that scope is known, filter before selecting the top results as in [Section 3.7](QA-3.7-ranked-retrieval-and-top-k.md). Once the candidate set has been returned, a later stage cannot recover a passage that never reached it.

**Augmentation** adds the retrieved evidence to the generator’s input. In a minimal system, this can be formatting a question and one passage. As traffic grows, an **evidence organizer** can also deduplicate, reorder, expand surrounding context, or pack excerpts into a budget. A separately implemented organizer is optional. Supplying the actual evidence to generation is still essential. Keeping the organizer visible as its own stage makes it possible to discover that a relevant result was retrieved and discarded during packing.

The **generator** reads the assembled input and produces the requested answer. It may summarize several passages, compare policies, or report that evidence is insufficient. A response validator can check the answer shape and that its cited IDs were supplied, like the validator in [Section 2.5](QA-2.5-validating-model-outputs.md). Citation membership cannot by itself tell you that the answer’s claim follows from the passage. Content support and applicability are separate checks for the full system.

```text
question + allowed IDs -> retrieval -> candidate IDs
                                          |
                                          v
                          organize -> evidence + question
                                          |
                                          v
                              generate -> validate reply
```

## Trace an answer through all three boundaries

This Python 3.13 experiment uses the [Chapter 3 corpus](QA-3.1-retrieval-problem.md), its [BM25 scorer](QA-3.5-bm25.md) and [top-k helper](QA-3.7-ranked-retrieval-and-top-k.md), and the renderer and fixture generator from [Section 5.1](QA-5.1-rag-definition.md). It uses Pydantic as installed in [Section 2.5](QA-2.5-validating-model-outputs.md), and makes no model or API call. Build the index once during setup. `retrieve` ranks against that index and applies the trusted allowlist before selecting candidates and loading their text. The scores use the fixture’s collection statistics. A production retriever must enforce the access boundary on every query and return only authorized results.

`organize` walks the candidate passages in order. For each one it builds a trial prompt containing the passages accepted so far plus the new candidate. It measures that assembled string so the labels and question count against the limit too. If adding the passage would grow the prompt too much, `kept` stays unchanged. The fixture uses character counts to make the transition easy to reproduce. Use the target model’s real input budget as in [Section 2.4](QA-2.4-token-counting-and-budgeting.md) for live requests.

Two calls use the same retrieval results. The first allows exactly enough room for the weekday policy. The second allows room only for the question and the source heading. The prompt preview in the output shows which IDs survived. `validate_reply` receives those surviving IDs as the only allowed citations. The test also checks that an empty allowlist returns no candidates.

Run [`ch5_3_core_rag_modules.py`](code/ch5_3_core_rag_modules.py) from `docs/RAG/code` with `.venv/bin/python -B ch5_3_core_rag_modules.py`.

```python
from ch2_5_validating_model_outputs import validate_reply
from ch3_1_retrieval_problem import CORPUS
from ch3_3_inverted_index import Postings, build_index
from ch3_5_bm25 import bm25
from ch3_7_ranked_retrieval_and_top_k import top_k
from ch5_1_rag_definition import QUESTION, fixture_generate, render_prompt


def retrieve(
    corpus: dict[str, str], index: Postings, lengths: dict[str, int],
    query: str, allowed: set[str], k: int,
) -> list[tuple[str, str]]:
    scores = bm25(index, lengths, query)
    return [(source_id, corpus[source_id]) for source_id, _ in top_k(scores, k, allowed)]


def organize(
    question: str, candidates: list[tuple[str, str]], max_chars: int
) -> tuple[str, list[str]]:
    kept = []
    prompt = render_prompt(question, kept)
    if len(prompt) > max_chars:
        raise ValueError("The question does not fit")
    for candidate in candidates:
        trial = [*kept, candidate]
        trial_prompt = render_prompt(question, trial)
        if len(trial_prompt) <= max_chars:
            kept = trial
            prompt = trial_prompt
    return prompt, [source_id for source_id, _ in kept]


def main() -> None:
    index, lengths = build_index(CORPUS)
    candidates = retrieve(CORPUS, index, lengths, QUESTION, {"A-2026", "CARRIER"}, 2)
    candidate_ids = [source_id for source_id, _ in candidates]
    assert candidate_ids == ["A-2026", "CARRIER"]
    assert retrieve(CORPUS, index, lengths, QUESTION, set(), 2) == []

    enough = len(render_prompt(QUESTION, [("A-2026", CORPUS["A-2026"])]))
    tight = len(render_prompt(QUESTION, []))
    print("Candidate IDs:", candidate_ids)
    for label, limit, expected_ids in [
        ("Policy fits", enough, ["A-2026"]), ("Question only", tight, []),
    ]:
        prompt, sent_ids = organize(QUESTION, candidates, limit)
        reply = validate_reply(fixture_generate(prompt), set(sent_ids))
        assert sent_ids == expected_ids
        assert reply.source_ids == expected_ids
        assert reply.status == ("answered" if expected_ids else "insufficient_evidence")
        print(f"{label}: prompt sources={sent_ids}, status={reply.status}")


if __name__ == "__main__":
    main()
```

```text
Candidate IDs: ['A-2026', 'CARRIER']
Policy fits: prompt sources=['A-2026'], status=answered
Question only: prompt sources=[], status=insufficient_evidence
```

The tight-budget outcome is a packing failure, even though ranking still found the right passage. If a real generator answers incorrectly with the right evidence present, inspect its instructions and its use of the source. If the evidence is absent from the retrieval trace itself, inspect the indexed content, labels, filters, and query. These cases call for different fixes.

## Try it yourself

A trace shows `A-2026` in the candidate list. The final prompt has an empty source list. Should Alder increase the number of returned candidates?

**Solution.** More candidates cannot make the existing one smaller. Check the organizer’s budget, what else occupies the input, and whether an intact shorter excerpt can be retrieved. Increasing candidate depth helps only when the required source is absent from the available candidates.

[Section 5.4](QA-5.4-origins-of-rag.md) returns to the original research to see how its component boundaries differ from this application flow.

## Sources

- [Retrieval-Augmented Generation for Large Language Models: A Survey](https://arxiv.org/abs/2312.10997), Gao et al., 2024 revision. Describes common retrieval, augmentation, and generation responsibilities.
- [RAG and Generative AI](https://learn.microsoft.com/en-us/azure/search/retrieval-augmented-generation-overview), Microsoft Learn. Shows application orchestration around search and model generation.
- [Enabling Large Language Models to Generate Text with Citations](https://aclanthology.org/2023.emnlp-main.398/), Gao et al., 2023. Studies the distinction between cited evidence and generated correctness.

Verified on: 2026-12-17
