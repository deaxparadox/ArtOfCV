# 5.1 How retrieved evidence changes what a model can answer

At 16:05, Alder’s support assistant tells an employee that Depot A still accepts orders for same-day dispatch. It confidently says the cutoff is 18:00. The current handbook says 16:00. [Chapter 3](QA-3-information-retrieval-basics.md) showed how to find that handbook passage, and [Chapter 4](QA-4-embeddings-and-vector-space.md) showed another way to find it when the question uses different wording. The remaining step is to put the retrieved passage where it can change the answer.

## Give the answer generator an external source

**Retrieval-augmented generation (RAG)** uses a retrieval component to obtain evidence for a request and a generator to produce output conditioned on that evidence. **Conditioned on** means the passage is an input that can affect the generated output. In an ordinary prompt-based implementation, the application puts the question and labeled excerpts in the request it sends to the model. The model also retains the language and associations learned during training, the [parametric knowledge](QA-1.2-parametric-and-retrieved-knowledge.md) from Chapter 1. The handbook is a separate, editable source. The part of the system that searches it provides **non-parametric memory** even when the retriever itself uses a model with learned parameters.

```text
question -> retrieve an eligible policy
   |                       |
   +---------> question + policy -> generator -> answer
```

The connection matters more than the choice of search technology. Alder may use the exact depot ID and a catalog lookup to locate an editable policy record. It may use the keyword engine from [Section 3.9](QA-3.9-search-engines-in-rag.md) when several handbook sections could apply. Either result can condition a generated answer. A search page that displays the matching passages gives users access to evidence directly. RAG adds a generation step that uses those results to answer or synthesize.

For the original ticket, the application retrieves the current weekday passage, keeps its ID, and hands the model the question plus that source. If the question is “Can we still dispatch at 16:05?”, the passage supplies the controlling time. The generator must still interpret the operation and retain the weekday scope in its answer. **Grounding** means supporting the generated claim with evidence. Merely placing a source in a prompt gives the model the opportunity to use it. A citation check has to establish that the cited passage actually supports the claim.

## Change only the retrieved record

The local Python 3.13 example asks the smaller question “What is Depot A’s weekday cutoff?” The demo receives a trusted document ID from application routing, using it as the key for an exact lookup. Here the **generator fixture** is a stand-in for the model. It recognizes one known policy sentence form in a labeled source line, then constructs the reply from the source ID and time it found. It performs no language-model inference. Keeping the function fixed makes it easy to see which part of the input changes the result.

`lookup` returns a list containing one ID and passage when the requested record exists. `render_prompt` puts the question and labeled sources on separate lines. It uses `json.dumps` so a line break inside the question is represented within one line of the fixture prompt. This small fixture accepts one-line passages with simple IDs. `fixture_generate` uses the first source line that matches the known form. The missing-record case produces an empty source list and the fixture abstains. Later pages add search across several documents and show how to organize their results.

Run [`ch5_1_rag_definition.py`](code/ch5_1_rag_definition.py) from `docs/RAG/code` with `.venv/bin/python -B ch5_1_rag_definition.py`.

```python
import json
import re


POLICY_LINE = re.compile(
    r"\[([A-Z0-9-]+)\] Depot A weekday dispatch cutoff is (\d{2}:\d{2})\."
)
QUESTION = "What is Depot A's weekday cutoff?"


def lookup(records: dict[str, str], source_id: str) -> list[tuple[str, str]]:
    passage = records.get(source_id)
    return [] if passage is None else [(source_id, passage)]


def render_prompt(question: str, evidence: list[tuple[str, str]]) -> str:
    lines = [f"Question: {json.dumps(question)}", "Sources:"]
    for source_id, text in evidence:
        if not re.fullmatch(r"[A-Z0-9-]+", source_id) or text.splitlines() != [text]:
            raise ValueError("The fixture expects one-line passages with simple IDs")
        lines.append(f"[{source_id}] {text}")
    return "\n".join(lines)


def fixture_generate(prompt: str) -> str:
    for line in prompt.splitlines()[2:]:
        match = POLICY_LINE.fullmatch(line)
        if match:
            source_id, cutoff = match.groups()
            return json.dumps({
                "status": "answered",
                "answer": f"The weekday cutoff is {cutoff}.",
                "source_ids": [source_id],
            })
    return json.dumps({
        "status": "insufficient_evidence",
        "answer": "There is no applicable cutoff in the supplied sources.",
        "source_ids": [],
    })


def main() -> None:
    records = {
        "A-2026": "Depot A weekday dispatch cutoff is 16:00.",
        "A-2026-R2": "Depot A weekday dispatch cutoff is 15:30.",
    }
    for source_id, expected in [("A-2026", "16:00"), ("A-2026-R2", "15:30"), ("missing", None)]:
        evidence = lookup(records, source_id)
        reply = json.loads(fixture_generate(render_prompt(QUESTION, evidence)))
        if expected is None:
            assert reply["status"] == "insufficient_evidence"
            assert reply["source_ids"] == []
        else:
            assert reply["status"] == "answered"
            assert expected in reply["answer"]
            assert reply["source_ids"] == [source_id]
        print(f"{source_id}: {reply['answer']} {reply['source_ids']}")

    multiline_question = QUESTION + "\nCan you cite the weekday rule?"
    assert len(render_prompt(multiline_question, []).splitlines()) == 2


if __name__ == "__main__":
    main()
```

```text
A-2026: The weekday cutoff is 16:00. ['A-2026']
A-2026-R2: The weekday cutoff is 15:30. ['A-2026-R2']
missing: There is no applicable cutoff in the supplied sources. []
```

The revision case supplies 15:30 under a different source ID. Both the time and the citation come from the new retrieval result. In a real model call, the generator could still misquote or ignore that record. The local test establishes the input dependency and no-evidence behavior of this fixture.

## Try it yourself

Alder updates the current handbook while the search index still points at the previous version. The generator closely follows the passage it receives. What will the employee learn, and which boundary would you inspect first?

**Solution.** The employee can get the superseded cutoff. Inspect which document version the retriever returned and which version was actually placed in the input. If the stale version reached the generator, fix freshness and applicability at the retrieval or ingestion boundary. An instruction to “answer from the sources” cannot repair an outdated source.

This example follows one passage into the input. [Section 5.2](QA-5.2-probabilistic-rag.md) shows a research formulation where several candidate passages contribute to the probability of an answer.

## Sources

- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401), Lewis et al., 2020. Defines a research architecture combining parametric generation with externally retrieved evidence.
- [RAG and Generative AI](https://learn.microsoft.com/en-us/azure/search/retrieval-augmented-generation-overview), Microsoft Learn. Explains application-level search, grounding, and generation.
- [Enabling Large Language Models to Generate Text with Citations](https://aclanthology.org/2023.emnlp-main.398/), Gao et al., 2023. Separates citation quality from the correctness of generated text.

Verified on: 2026-12-17
