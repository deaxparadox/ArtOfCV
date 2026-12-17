# Chapter 10. Vector Stores and Approximate Nearest-Neighbour Search

Alder’s dispatch assistant has vectors for policies, carrier schedules, and printer runbooks. Scanning every vector gives a simple reference, but the work grows with the collection. This chapter follows how the team speeds up search, measures which neighbours are lost, keeps authorization in the query path, and tests the index through a policy withdrawal and restore.

Run the examples from `docs/RAG/code` with Python 3.13 and `.venv/bin/python -B`. The graph experiment in Section 10.3 uses pinned Faiss and NumPy versions and includes its installation command. The other examples use Python’s standard library and chapter scripts where indicated.

- [10.1 Find the exact neighbours before approximating](QA-10.1-exact-vector-search.md)
- [10.2 Follow the shortcuts an approximate index takes](QA-10.2-ann-index-families.md)
- [10.3 Tune recall, latency, and memory together](QA-10.3-recall-latency-and-memory.md)
- [10.4 Compress vectors and see which neighbours move](QA-10.4-vector-quantization.md)
- [10.5 Keep eligible neighbours in the search](QA-10.5-filtered-vector-search.md)
- [10.6 Choose where vector search belongs](QA-10.6-vector-store-architectures.md)
- [10.7 Combine exact clues, meaning, and token-level matches](QA-10.7-hybrid-sparse-and-multi-vector-search.md)
- [10.8 Keep search current through writes, failures, and restores](QA-10.8-operating-vector-stores.md)
- [10.9 Select a vector store with a workload trial](QA-10.9-vector-store-selection-checklist.md)

[Back to the roadmap](README.md#chapter-10-vector-stores-and-approximate-nearest-neighbour-search)
