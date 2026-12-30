# Chapter 15. Sparse, Dense, and Hybrid Retrieval

A dispatcher types `E-4022` and vector search offers the page for `E-4021`. Another asks who may drive the lift truck and keyword search offers lost shipments. Each method fails where the other one has the information. This chapter runs both, merges them, finds out why the first merge makes things worse, and asks how much evidence it takes to claim the result is better.

Run the examples from `docs/RAG/code` with Python 3.13 and `.venv/bin/python -B`, using the MiniLM setup from [Section 4.2](QA-4.2-from-counts-to-transformers.md). Most sections share the 18 passages and 18 labelled questions in [`ch15_alder.py`](code/ch15_alder.py). The collection was written for this chapter, so its numbers show how the mechanisms behave and are not benchmarks. The term weights in Section 15.2 and the context notes in Section 15.6 are written by hand and labelled as such.

- [15.1 Two retrievers that fail on different questions](QA-15.1-sparse-and-dense-failure-modes.md)
- [15.2 Sparse vectors that have learned which words matter](QA-15.2-learned-sparse-representations.md)
- [15.3 Hybrid search: run both and merge](QA-15.3-hybrid-search.md)
- [15.4 Merge by rank, or repair the scores first](QA-15.4-rank-and-score-fusion.md)
- [15.5 Tune the balance, and do not fool yourself](QA-15.5-tuning-the-dense-sparse-balance.md)
- [15.6 Contextual BM25](QA-15.6-contextual-bm25-preview.md)
- [15.7 Cast wide first, then narrow](QA-15.7-multi-stage-retrieval.md)
- [15.8 Is hybrid actually better, on your data?](QA-15.8-evaluating-hybrid-retrieval.md)

[Back to the roadmap](README.md#chapter-15-sparse-dense-and-hybrid-retrieval)
