# Chapter 5. What retrieval-augmented generation is

Alder’s support assistant can search for a policy. It still needs a dependable way to carry the applicable passage into the model’s input and show what supports the answer. This chapter connects the search and generation pieces, traces what happens when the handbook changes, and examines when a simpler workflow already meets the need.

The runnable examples use Python 3.13 from `docs/RAG/code`. They reuse the existing virtual environment and the validator dependency from [Section 2.5](QA-2.5-validating-model-outputs.md). The pipeline runs local search and uses a deterministic generator fixture so you can inspect how evidence changes the result.

- [5.1 How retrieved evidence changes what a model can answer](QA-5.1-rag-definition.md)
- [5.2 How several passages can contribute to an answer probability](QA-5.2-probabilistic-rag.md)
- [5.3 Retriever, evidence organizer, and generator](QA-5.3-core-rag-modules.md)
- [5.4 REALM, RAG, RETRO, and the origins of retrieval-augmented models](QA-5.4-origins-of-rag.md)
- [5.5 What RAG buys when the evidence keeps changing](QA-5.5-why-use-rag.md)
- [5.6 Choose between RAG, fine-tuning, long context, tools, and search](QA-5.6-choosing-rag-or-alternatives.md)
- [5.7 How RAG architectures grow as retrieval problems change](QA-5.7-rag-architecture-paradigms.md)
- [5.8 Trace indexing, retrieval, augmentation, and generation](QA-5.8-rag-workflow-phases.md)
- [5.9 When retrieval-augmented generation earns its place](QA-5.9-when-to-skip-rag.md)
- [5.10 Read the roadmap through a single RAG request](QA-5.10-reading-the-roadmap.md)

[Back to the roadmap](README.md#chapter-5-what-rag-is-and-what-it-is-not)
