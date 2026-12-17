# Chapter 9. Embedding Models in Practice

Alder’s dispatch assistant must find the weekday cutoff when a caller describes it in their own words, find printer procedures by error code, and handle questions in more than one language. This chapter follows the team from choosing an encoder through preparing and indexing its inputs, testing it on real retrieval requirements, and upgrading it while searches are still running.

Run the examples from `docs/RAG/code` with Python 3.13 and `.venv/bin/python -B`. The retrieval evaluation uses the pinned MiniLM artifacts and packages from [Section 4.2](QA-4.2-from-counts-to-transformers.md). The other scripts use Python’s standard library.

- [9.1 Choose an embedding model against the work it must do](QA-9.1-choosing-an-embedding-model.md)
- [9.2 Decide who runs the encoder](QA-9.2-hosted-vs-self-hosted.md)
- [9.3 Prepare queries and passages for their roles](QA-9.3-query-vs-document-encoding.md)
- [9.4 Batch and cache embeddings within service limits](QA-9.4-batching-caching-and-rate-limits.md)
- [9.5 Evaluate retrieval on questions Alder actually receives](QA-9.5-evaluating-embedding-candidates.md)
- [9.6 Decide whether Alder needs to adapt its encoder](QA-9.6-domain-adaptation-and-fine-tuning.md)
- [9.7 Use long context without losing the passage](QA-9.7-long-context-embedders.md)
- [9.8 Re-embed the corpus and switch query and index together](QA-9.8-migrating-embedding-models.md)

[Back to the roadmap](README.md#chapter-9-embedding-models-in-practice)
