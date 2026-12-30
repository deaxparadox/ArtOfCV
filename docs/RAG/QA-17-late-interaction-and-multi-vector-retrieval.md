# Chapter 17. Late Interaction and Multi-Vector Retrieval

A customer writes `my box got squashed` and the answer says to photograph a damaged parcel. The links are between particular words, and a single vector per passage has nowhere to keep them. This chapter keeps a vector for every token, compares them when the question arrives, and then works through what that costs: storage, database support and system design. Keeping the links does not guarantee winning with them, and on this very question the right passage still comes fourth.

Run the examples from `docs/RAG/code` with Python 3.13 and `.venv/bin/python -B`. They use the MiniLM setup of [Section 4.2](QA-4.2-from-counts-to-transformers.md), the cross-encoder of [Section 16.1](QA-16.1-bi-encoder-vs-cross-encoder-reranking.md), and a small ColBERT model whose download is shown in Section 17.1. The corpus and questions are Chapter 15's, written for teaching, so counts from them are not benchmarks. The page vectors in Section 17.6 are written by hand.

- [17.1 ColBERT: keep a vector for every token](QA-17.1-colbert-and-maxsim.md)
- [17.2 Between a bi-encoder and a cross-encoder](QA-17.2-between-bi-encoders-and-cross-encoders.md)
- [17.3 What all those vectors cost, and how to shrink them](QA-17.3-storage-compression-and-pooling.md)
- [17.4 Why multi-vector data is awkward for a vector database](QA-17.4-multi-vector-database-support.md)
- [17.5 Let one vector choose, and many vectors decide](QA-17.5-two-stage-late-interaction.md)
- [17.6 Late interaction for pages and images](QA-17.6-late-interaction-for-pages.md)

[Back to the roadmap](README.md#chapter-17-late-interaction-and-multi-vector-retrieval)
