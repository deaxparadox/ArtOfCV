# Chapter 23. Long Context, Memory and RAG Together

Alder's dispatch desk has two short handbooks, its own and its partner Birch's. A colleague asks, "Why build a search index at all? Models now read hundreds of pages. Paste the handbooks in and ask."

For two handbooks, that may be the right design. This chapter works out when it stops being right, what to do in between, and where a conversation's memory fits.

A **context window** is the most text a model can take in one request, counted in **tokens**, pieces of words ([Section 1.4](QA-1.4-context-window.md)). **Long-context prompting** puts whole documents in it. **RAG** searches first and sends only the passages found.

The examples use the handbooks and questions of [Chapter 19](QA-19-hierarchical-tree-and-multi-granularity-retrieval.md), in `code/ch19_alder.py`. Run them from `docs/RAG/code` with `.venv/bin/python -B`. They use the local embedding, reranking and FLAN-T5-small models of earlier chapters. No paid service is called.

- [23.1 RAG or long context](QA-23.1-rag-vs-long-context.md)
- [23.2 Routing on the model's own doubt](QA-23.2-self-routing.md)
- [23.3 Compression and selective inclusion](QA-23.3-compression-and-selective-inclusion.md)
- [23.4 Retrieve well, then decide how much](QA-23.4-retrieve-then-decide-how-much.md)
- [23.5 Caching stable documents](QA-23.5-caching-stable-documents.md)
- [23.6 Conversation memory and document retrieval](QA-23.6-conversation-memory-vs-documents.md)

[Back to the roadmap](README.md#chapter-23-long-context-memory-and-rag-together)
