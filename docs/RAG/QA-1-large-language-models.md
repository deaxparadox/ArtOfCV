# Chapter 1. Large language models from a RAG builder's chair

Alder's support assistant tells an employee that Depot A will ship a part after the actual dispatch cutoff. By following one ticket through the system, this chapter shows how a language model produces a plausible answer, what happens when the service supplies the right evidence, and which decisions belong in the backend.

The chapter starts with ordinary text and assumes no prior knowledge of retrieval-augmented generation. The runnable examples use Python 3.13. See the setup in Section 1.1 for the virtual environment and the tokenizer dependency.

- [1.1 What a language model actually predicts](QA-1.1-next-token-prediction.md)
- [1.2 What the model learned and what the service fetches](QA-1.2-parametric-and-retrieved-knowledge.md)
- [1.3 Why fluent answers can be wrong, stale, or unsupported](QA-1.3-hallucinations-and-stale-knowledge.md)
- [1.4 The context window and the evidence budget](QA-1.4-context-window.md)
- [1.5 Prompts, message roles, and examples](QA-1.5-prompts-and-roles.md)
- [1.6 Sampling, output budgets, and stopping](QA-1.6-sampling-controls.md)
- [1.7 Structured outputs and checks at the application boundary](QA-1.7-structured-outputs.md)
- [1.8 Tool calling connects the model to a retriever](QA-1.8-tool-calling.md)
- [1.9 Streaming, latency, and token-based pricing](QA-1.9-streaming-latency-and-cost.md)
- [1.10 Prompt caching and the cost of repeated input](QA-1.10-prompt-caching.md)
- [1.11 Choosing a model for the work it has to do](QA-1.11-model-selection.md)

[Back to the roadmap](README.md#chapter-1-large-language-models-seen-from-a-rag-builders-chair)
