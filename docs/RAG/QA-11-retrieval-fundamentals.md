# Chapter 11. Retrieval Fundamentals

Alder’s assistant can find the 15:30 weekday cutoff, but a useful retrieval response may also need the holiday exception, the exact handbook revision, and a decision about whether enough evidence arrived in time. This chapter follows a dispatcher’s question through embedding, ranking, filtering, expansion, and the retrieval deadline.

Run the examples from `docs/RAG/code` with Python 3.13 and `.venv/bin/python -B`. Section 11.1 uses the pinned MiniLM model and packages from [Section 4.2](QA-4.2-from-counts-to-transformers.md). The other examples use Python’s standard library and reuse the exact search helper where indicated.

- [11.1 Follow a question from embedding to ranked chunks](QA-11.1-retrieval-query-path.md)
- [11.2 Decide how many hits to keep and when to abstain](QA-11.2-top-k-and-no-good-match.md)
- [11.3 Spend the evidence budget on complementary passages](QA-11.3-diversity-and-deduplication.md)
- [11.4 Build metadata filters from the right authority](QA-11.4-metadata-filters-in-retrieval.md)
- [11.5 Expand a hit only as far as its evidence needs](QA-11.5-expanding-retrieved-chunks.md)
- [11.6 Keep retrieval inside a request deadline](QA-11.6-retrieval-latency-budget.md)

[Back to the roadmap](README.md#chapter-11-retrieval-fundamentals)
