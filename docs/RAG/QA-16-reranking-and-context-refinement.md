# Chapter 16. Reranking and Context Refinement

Someone asks for the aisle of `PX-100B` and the first stage offers the wrong wrap first. The right passage is in the list, one place down. This chapter takes a short list of candidates and improves it: rerank it, cut it, remove repetitions, order it, and then decide which of those steps were worth their cost.

Run the examples from `docs/RAG/code` with Python 3.13 and `.venv/bin/python -B`. They use the MiniLM setup of [Section 4.2](QA-4.2-from-counts-to-transformers.md), the FLAN-T5 generator of [Section 13.2](QA-13.2-wiring-the-rag-pipeline.md), and a small cross-encoder whose download is shown in Section 16.1. The corpus and questions are Chapter 15's, written for teaching. Counts from 18 questions show how mechanisms behave and are not benchmarks.

- [16.1 A second reader that sees question and passage together](QA-16.1-bi-encoder-vs-cross-encoder-reranking.md)
- [16.2 Asking a language model to judge the order](QA-16.2-llm-based-rerankers.md)
- [16.3 The funnel: how wide, then how few](QA-16.3-the-retrieval-funnel.md)
- [16.4 Cut the sentences nobody asked for](QA-16.4-context-filtering-and-compression.md)
- [16.5 Three copies of one fact](QA-16.5-deduplication-and-diversification.md)
- [16.6 The same passages in a different order](QA-16.6-reordering-for-the-generator.md)
- [16.7 When a second look is not worth paying for](QA-16.7-when-reranking-is-not-worth-it.md)

[Back to the roadmap](README.md#chapter-16-reranking-and-context-refinement)
