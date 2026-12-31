# Chapter 18. Contextual Retrieval

A sentence cut out of a document often no longer says whose it is or when it applied. This chapter puts that information back before indexing, using three near-identical dispatch policies so the damage and the repair can be counted. The measured contexts are mostly written by hand, with one trial of a small local model in 18.2; the Claude API call that would generate them is shown and tested with a stand-in, not run.

Run the scripts from `docs/RAG/code` with `.venv/bin/python -B <script>`, using the local embedding model set up in Chapter 9.

- [18.1 Chunks that lost their owner](QA-18.1-chunks-that-lost-their-owner.md)
- [18.2 Contextual embeddings](QA-18.2-contextual-embeddings.md)
- [18.3 Contextual BM25](QA-18.3-contextual-bm25.md)
- [18.4 Reading the published results](QA-18.4-reading-the-published-results.md)
- [18.5 Prompt caching for context generation](QA-18.5-prompt-caching-for-context-generation.md)
- [18.6 Implementation considerations](QA-18.6-implementation-considerations.md)
- [18.7 When a long prompt is better](QA-18.7-when-a-long-prompt-is-better.md)
- [18.8 Titles, summaries and questions](QA-18.8-titles-summaries-and-questions.md)

[Back to the roadmap](README.md#chapter-18-contextual-retrieval)
