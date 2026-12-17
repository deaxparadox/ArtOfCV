# Chapter 12. Prompt Construction and Generation

Alder has retrieved a weekday cutoff, a holiday exception, and several nearby passages. The generator must use the applicable evidence, cite the version it saw, and say when a required rule is still missing. This chapter follows those passages from prompt assembly to a validated answer and shows where conversation history, streaming, and caching affect the result.

Run the examples from `docs/RAG/code` with Python 3.13 and `.venv/bin/python -B`. Sections 12.1 and 12.9 use the `tiktoken` setup from [Section 1.1](QA-1.1-next-token-prediction.md). The other scripts use Python’s standard library. The model responses in the fixtures are illustrative. The token counts come from the local tokenizer.

- [12.1 Assemble evidence the model can find and cite](QA-12.1-assembling-prompt-context.md)
- [12.2 Tell the generator what the evidence can support](QA-12.2-grounding-and-insufficient-context.md)
- [12.3 Resolve each citation to the evidence the model saw](QA-12.3-citations-and-source-links.md)
- [12.4 Test where the model uses evidence in a long prompt](QA-12.4-position-effects-in-long-contexts.md)
- [12.5 Carry the conversation forward and retrieve fresh evidence](QA-12.5-multi-turn-context.md)
- [12.6 Return answers in a format the caller can validate](QA-12.6-structured-answer-formats.md)
- [12.7 Resolve policy scope before declaring a conflict](QA-12.7-conflicting-and-duplicate-passages.md)
- [12.8 Stream progress while required evidence is still pending](QA-12.8-streaming-with-pending-retrieval.md)
- [12.9 Reuse stable prompt prefixes while refreshing evidence](QA-12.9-prompt-caching-for-rag.md)

[Back to the roadmap](README.md#chapter-12-prompt-construction-and-generation)
