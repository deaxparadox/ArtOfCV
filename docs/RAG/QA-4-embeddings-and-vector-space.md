# Chapter 4. Embeddings and vector space

Alder’s keyword engine can find an exact error code, but a paraphrased support question can still miss the current policy. This chapter builds a second retrieval path using vectors. It follows the same handbook through encoding and similarity, candidate retrieval and reranking, then checks which questions a real embedding model gets right.

The examples use Python 3.13 and run from `docs/RAG/code`. Section 4.2 installs the dependencies and downloads the pinned MiniLM artifacts into the existing virtual environment. Sections 4.9 and 4.10 reuse that model for local inference.

- [4.1 From words to vectors and nearest neighbors](QA-4.1-meaning-as-geometry.md)
- [4.2 From count vectors to transformer passage embeddings](QA-4.2-from-counts-to-transformers.md)
- [4.3 Cosine, dot product, and Euclidean distance](QA-4.3-similarity-measures.md)
- [4.4 Why a bi-encoder retrieves and a cross-encoder reranks](QA-4.4-bi-encoders-and-cross-encoders.md)
- [4.5 Contrastive learning, positive pairs, and hard negatives](QA-4.5-contrastive-learning.md)
- [4.6 Dense, sparse, and multi-vector representations](QA-4.6-dense-sparse-and-multi-vector.md)
- [4.7 Embedding dimensions, truncation, and quantization](QA-4.7-dimensions-and-quantization.md)
- [4.8 Multilingual and multimodal embeddings](QA-4.8-multilingual-and-multimodal.md)
- [4.9 What embedding benchmarks can tell you about retrieval](QA-4.9-embedding-benchmarks.md)
- [4.10 Embedding failure modes and the privacy of vectors](QA-4.10-embedding-limits-and-privacy.md)

[Back to the roadmap](README.md#chapter-4-embeddings-and-vector-space)
