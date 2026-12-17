# Chapter 13. Your First End-to-End RAG System

Alder’s dispatch assistant needs to find the weekday cutoff, answer printer questions, and show which handbook material supported the response. Start with three short documents and an in-memory lexical search. Then run a complete local pipeline with MiniLM for retrieval and Flan-T5 for generation. Ten questions expose where the evidence and the generated answer can fail independently.

Run the examples from `docs/RAG/code` with Python 3.13 and `.venv/bin/python -B`. Section 13.1 uses the standard library and earlier lexical search scripts. Sections 13.2 and 13.4–13.6 use the MiniLM setup from [Section 4.2](QA-4.2-from-counts-to-transformers.md) and the pinned Flan-T5 artifacts installed in [Section 13.2](QA-13.2-wiring-the-rag-pipeline.md). Model inference runs locally on the CPU after the artifacts are downloaded.

- [13.1 Build a RAG system small enough to inspect](QA-13.1-small-in-memory-rag.md)
- [13.2 Wire ingestion, retrieval, prompting, and real generation](QA-13.2-wiring-the-rag-pipeline.md)
- [13.3 Choose a framework when it helps operate the pipeline](QA-13.3-frameworks-and-orchestration.md)
- [13.4 Run ten questions with known evidence and answers](QA-13.4-ten-question-test-harness.md)
- [13.5 Read the prompt before blaming the model](QA-13.5-first-failure-autopsy.md)
- [13.6 Find the questions that need more than one retrieval pass](QA-13.6-where-naive-rag-breaks.md)

[Back to the roadmap](README.md#chapter-13-your-first-end-to-end-rag-system)
