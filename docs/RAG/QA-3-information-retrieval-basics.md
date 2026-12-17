# Chapter 3. Information retrieval basics

Alder's support assistant can read a policy when it knows the exact data endpoint. When the answer might be in any of several handbook versions or repair runbooks, the service first has to find the right passage. This chapter builds that search from a literal text scan to an inverted index and then uses the same documents to test ranking and run a real keyword engine.

The examples use Python 3.13 and share a small fictional corpus. Keep the scripts together in `docs/RAG/code` and use the virtual environment from [Section 1.1](QA-1.1-next-token-prediction.md). The final example uses the FTS5 module in the SQLite library linked to Python.

- [3.1 What search has to find](QA-3.1-retrieval-problem.md)
- [3.2 Tokenization, normalization, and vocabulary choices](QA-3.2-tokenization-and-normalization.md)
- [3.3 Build an inverted index and walk its postings](QA-3.3-inverted-index.md)
- [3.4 Boolean retrieval, term frequency, and TF-IDF](QA-3.4-boolean-and-tf-idf.md)
- [3.5 BM25 and the diminishing value of repeated terms](QA-3.5-bm25.md)
- [3.6 Precision, recall, and the cost of a wider search](QA-3.6-precision-and-recall.md)
- [3.7 Ranked retrieval and choosing the top k results](QA-3.7-ranked-retrieval-and-top-k.md)
- [3.8 Where keyword search excels and where wording gets in the way](QA-3.8-lexical-strengths-and-blind-spots.md)
- [3.9 Put a keyword search engine behind a RAG service](QA-3.9-search-engines-in-rag.md)

[Back to the roadmap](README.md#chapter-3-information-retrieval-basics-search-before-vectors)
