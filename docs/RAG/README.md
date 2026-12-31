# Retrieval-Augmented Generation (RAG): The Full Roadmap

# Table of Contents (Basic to Advanced)

> Built on 2026-12-16 from current surveys, primary papers and engineering write-ups (see Sources at the end). Nothing was removed for being "too easy" or "too advanced." Where a detail could not be confirmed, it is marked `[Unverified]`.

---

## Roadmap at a Glance

| Part | Theme | Chapters |
|---|---|---|
| 0 | Foundations (LLMs, search, embeddings, what RAG is) | 1–5 |
| 1 | The Naive RAG Pipeline, built end to end | 6–13 |
| 2 | Advanced Retrieval (the "Advanced" and "Modular" RAG layer) | 14–23 |
| 3 | Generation, Reasoning, and Training | 24–28 |
| 4 | Agentic RAG | 29–33 |
| 5 | Evaluation | 34–40 |
| 6 | Production Engineering | 41–48 |
| 7 | Security, Privacy, and Safety | 49–53 |
| 8 | Applications and Tooling | 54–55 |
| 9 | Frontier and Research Landscape | 56–58 |
| 10 | Capstone | 59 |
| 11 | Question Banks | 60–65 |

---

## PART 0: Foundations

### Chapter 1: Large Language Models, Seen from a RAG Builder's Chair

[Chapter 1 guide](QA-1-large-language-models.md)

- **1.1** [What an LLM actually does: next-token prediction, tokens vs words, tokenizers](QA-1.1-next-token-prediction.md)
- **1.2** [Parametric knowledge (what is baked into weights) vs non-parametric knowledge (what is fetched at query time)](QA-1.2-parametric-and-retrieved-knowledge.md)
- **1.3** [Why models hallucinate, why knowledge goes stale (training cutoff), why private data is invisible to a base model](QA-1.3-hallucinations-and-stale-knowledge.md)
- **1.4** [Context window: what it is, what fills it (system prompt, history, retrieved text, output), and why "effective" context can be shorter than the advertised one](QA-1.4-context-window.md)
- **1.5** [Prompts: system vs user vs assistant roles, few-shot examples, instructions that constrain answers to supplied text](QA-1.5-prompts-and-roles.md)
- **1.6** [Sampling controls: temperature, top-p, max output tokens, stop sequences](QA-1.6-sampling-controls.md)
- **1.7** [Structured outputs (JSON mode, schema-constrained decoding) and why RAG pipelines depend on them](QA-1.7-structured-outputs.md)
- **1.8** [Tool / function calling as the bridge between a model and a retriever](QA-1.8-tool-calling.md)
- **1.9** [Streaming, latency components (time to first token vs total), token-based pricing](QA-1.9-streaming-latency-and-cost.md)
- **1.10** [Prompt caching: what it is and why it matters for RAG cost](QA-1.10-prompt-caching.md)
- **1.11** [Model families and sizes: large vs small models, open-weight vs hosted APIs, reasoning models](QA-1.11-model-selection.md)

### Chapter 2: Working with LLM and Data APIs (Language-Agnostic Engineering Basics)

[Chapter 2 guide](QA-2-working-with-llm-and-data-apis.md)

- **2.1** [HTTP APIs, JSON, authentication keys, environment variables and secret handling](QA-2.1-http-json-and-api-keys.md)
- **2.2** [Request lifecycle for a chat/completions call; streaming responses](QA-2.2-request-lifecycle-and-streaming.md)
- **2.3** [Rate limits, retries with exponential backoff and jitter, timeouts, idempotency](QA-2.3-retries-timeouts-and-idempotency.md)
- **2.4** [Token counting and budgeting in code](QA-2.4-token-counting-and-budgeting.md)
- **2.5** [Schema validation of model outputs (typed models, validation libraries)](QA-2.5-validating-model-outputs.md)
- **2.6** [Async and batch calls; concurrency limits](QA-2.6-async-batch-and-concurrency.md)
- **2.7** [Notebooks vs scripts vs services; project layout, dependency management, version control for prompts and configs](QA-2.7-project-layout-and-versioning.md)
- **2.8** [Reproducibility: pinning model versions, seeds, logging inputs and outputs](QA-2.8-reproducibility-and-replay.md)

### Chapter 3: Information Retrieval Basics (Search Before Vectors)

[Chapter 3 guide](QA-3-information-retrieval-basics.md)

- **3.1** [The retrieval problem: corpus, document, query, relevance, ranking](QA-3.1-retrieval-problem.md)
- **3.2** [Tokenization, normalization, stop words, stemming vs lemmatization](QA-3.2-tokenization-and-normalization.md)
- **3.3** [The inverted index: postings lists, how keyword search is fast](QA-3.3-inverted-index.md)
- **3.4** [Boolean retrieval, term frequency, inverse document frequency (TF-IDF)](QA-3.4-boolean-and-tf-idf.md)
- **3.5** [BM25: why it improves on TF-IDF (term saturation, document length normalization)](QA-3.5-bm25.md)
- **3.6** [Precision, recall, and the precision-recall trade-off in plain language](QA-3.6-precision-and-recall.md)
- **3.7** [Ranked retrieval vs set retrieval; top-k](QA-3.7-ranked-retrieval-and-top-k.md)
- **3.8** [Strengths and blind spots of lexical search (exact IDs and error codes vs synonyms and paraphrase)](QA-3.8-lexical-strengths-and-blind-spots.md)
- **3.9** [Classic search engines and their role as retrievers inside RAG](QA-3.9-search-engines-in-rag.md)

### Chapter 4: Embeddings and Vector Space

[Chapter 4 guide](QA-4-embeddings-and-vector-space.md)

- **4.1** [From words to vectors: the idea of meaning as geometry](QA-4.1-meaning-as-geometry.md)
- **4.2** [Evolution: count vectors, word embeddings, sentence/passage embeddings from transformers](QA-4.2-from-counts-to-transformers.md)
- **4.3** [Similarity measures: cosine similarity, dot product, Euclidean distance; normalization and when each is equivalent](QA-4.3-similarity-measures.md)
- **4.4** [Bi-encoders vs cross-encoders (and why the first retrieves while the second reranks)](QA-4.4-bi-encoders-and-cross-encoders.md)
- **4.5** [How embedding models are trained: contrastive learning, positive and negative pairs, hard negatives](QA-4.5-contrastive-learning.md)
- **4.6** [Dense vs sparse vs multi-vector representations](QA-4.6-dense-sparse-and-multi-vector.md)
- **4.7** [Embedding dimensionality, Matryoshka-style truncation, quantized embeddings](QA-4.7-dimensions-and-quantization.md)
- **4.8** [Multilingual and multimodal embeddings (text, image, audio, code)](QA-4.8-multilingual-and-multimodal.md)
- **4.9** [Benchmarks for embedding quality (MTEB and its limits for retrieval-specific behaviour)](QA-4.9-embedding-benchmarks.md)
- **4.10** [Known limits: out-of-domain drift, negation, numbers, exact identifiers, embedding inversion](QA-4.10-embedding-limits-and-privacy.md)

### Chapter 5: What RAG Is, and What It Is Not

[Chapter 5 guide](QA-5-what-rag-is.md)

- **5.1** [The definition: coupling a generator with a non-parametric retrieval module so answers are conditioned on fetched evidence](QA-5.1-rag-definition.md)
- **5.2** [The probabilistic view: answer likelihood as a sum over retrieved documents (P(y|x) = Σ P(y|x,d)·P(d|x))](QA-5.2-probabilistic-rag.md)
- **5.3** [The three core modules: retriever, (optional) augmentation/organizer, generator](QA-5.3-core-rag-modules.md)
- **5.4** [Origins: retrieval-augmented language models in research (REALM, the original RAG paper, RETRO) and how they differ from today's prompt-based RAG](QA-5.4-origins-of-rag.md)
- **5.5** [Why RAG: factual grounding, freshness, traceability/citations, private data, no retraining for each update](QA-5.5-why-use-rag.md)
- **5.6** [RAG vs fine-tuning vs long-context prompting vs tool use vs plain search: a decision table](QA-5.6-choosing-rag-or-alternatives.md)
- **5.7** [Paradigm progression: Naive RAG → Advanced RAG (pre-retrieval, retrieval, post-retrieval optimization) → Modular RAG → Graph RAG → Agentic RAG](QA-5.7-rag-architecture-paradigms.md)
- **5.8** [The workflow phases: indexing, search/retrieval, prompting/augmentation, generation](QA-5.8-rag-workflow-phases.md)
- **5.9** [When *not* to use RAG](QA-5.9-when-to-skip-rag.md)
- **5.10** [Reading the map: how this book's parts line up with the pipeline](QA-5.10-reading-the-roadmap.md)

---

## PART 1: The Naive RAG Pipeline, Built End to End

### Chapter 6: Data Sources and Ingestion

[Chapter 6 guide](QA-6-data-sources-and-ingestion.md)

- **6.1** [Source types: PDFs, HTML/web pages, Office files, wikis, tickets, chat logs, email, code repositories, databases, APIs, audio/video transcripts](QA-6.1-data-sources.md)
- **6.2** [Connectors, crawlers, and sync strategies (full vs incremental)](QA-6.2-connectors-and-sync.md)
- **6.3** [Parsing: text-layer extraction vs OCR vs layout-aware parsing; tables, headers/footers, multi-column pages, figures](QA-6.3-document-parsing.md)
- **6.4** [Cleaning: boilerplate removal, encoding problems, de-duplication and near-duplicate detection](QA-6.4-cleaning-and-deduplication.md)
- **6.5** [Document identity: stable IDs, versions, source URLs, timestamps](QA-6.5-document-identity-and-versioning.md)
- **6.6** [Quality gates: what to reject at the door, ingestion logs, quarantine for bad files](QA-6.6-ingestion-quality-gates.md)
- **6.7** [Why "garbage in, garbage retrieved" is the dominant failure in practice](QA-6.7-debugging-ingestion-failures.md)

### Chapter 7: Chunking

[Chapter 7 guide](QA-7-chunking.md)

- **7.1** [Why chunk at all: embedding input limits, retrieval granularity, noise vs context](QA-7.1-why-chunk-documents.md)
- **7.2** [Strategies: fixed-size, recursive/separator-based, sentence-based, token-aware, semantic (breakpoint-based), structure-aware (headings, sections, tables), hierarchical (parent-child), proposition-level, late chunking](QA-7.2-chunking-strategies.md)
- **7.3** [Chunk size and overlap trade-offs; how optimal size depends on dataset and embedding model](QA-7.3-chunk-size-and-overlap.md)
- **7.4** [Chunks with lost context: the "which company, which quarter?" problem](QA-7.4-lost-chunk-context.md)
- **7.5** [Chunk enrichment: titles, section paths, summaries, generated context (preview of Chapter 18)](QA-7.5-chunk-enrichment.md)
- **7.6** [Chunking tables, code, slides, transcripts, and conversational data](QA-7.6-chunking-structured-sources.md)
- **7.7** [Measuring chunking quality: recall vs wasted tokens](QA-7.7-measuring-chunking-quality.md)
- **7.8** [Common mistakes: blind character cuts, ignoring document structure](QA-7.8-chunking-mistakes-and-checks.md)

### Chapter 8: Metadata, Schema, and Index Design

[Chapter 8 guide](QA-8-metadata-schema-and-index-design.md)

- [**8.1** What to store with each chunk: text, source, section, page, author, date, language, doc type, version, permissions](QA-8.1-what-to-store-with-each-chunk.md)
- [**8.2** Chunk lineage: chunk → parent section → document](QA-8.2-chunk-lineage.md)
- [**8.3** Metadata for filtering vs metadata for display vs metadata for ranking](QA-8.3-filter-display-and-ranking-metadata.md)
- [**8.4** Designing for access patterns: which filters will queries need?](QA-8.4-designing-for-access-patterns.md)
- [**8.5** Handling updates and deletes: chunk IDs, tombstones, re-indexing](QA-8.5-updates-and-deletes.md)
- [**8.6** Namespaces, collections, and multi-index layouts](QA-8.6-namespaces-collections-and-multi-index-layouts.md)

### Chapter 9: Embedding Models in Practice

[Chapter 9 guide](QA-9-embedding-models-in-practice.md)

- [**9.1** Choosing a model: quality, dimension, context length, language coverage, latency, cost, licence](QA-9.1-choosing-an-embedding-model.md)
- [**9.2** Hosted API vs open-weight self-hosted models](QA-9.2-hosted-vs-self-hosted.md)
- [**9.3** Query vs document encoding (asymmetric search, instruction/prefix conventions)](QA-9.3-query-vs-document-encoding.md)
- [**9.4** Batch embedding at scale; caching embeddings; handling rate limits](QA-9.4-batching-caching-and-rate-limits.md)
- [**9.5** Evaluating candidates on *your* data rather than only on public leaderboards](QA-9.5-evaluating-embedding-candidates.md)
- [**9.6** Domain adaptation and fine-tuning embeddings (preview of Chapter 27)](QA-9.6-domain-adaptation-and-fine-tuning.md)
- [**9.7** Long-context embedders and what they change about chunking](QA-9.7-long-context-embedders.md)
- [**9.8** Model upgrades: why changing the embedding model means re-embedding the corpus, and how to migrate safely](QA-9.8-migrating-embedding-models.md)

### Chapter 10: Vector Stores and Approximate Nearest-Neighbour Search

[Chapter 10 guide](QA-10-vector-stores-and-approximate-nearest-neighbour-search.md)

- [**10.1** Exact (brute-force) search and why it stops scaling](QA-10.1-exact-vector-search.md)
- [**10.2** ANN index families: graph-based (HNSW), inverted-file (IVF), product quantization, disk-based approaches](QA-10.2-ann-index-families.md)
- [**10.3** The recall–latency–memory triangle and the tuning knobs that control it](QA-10.3-recall-latency-and-memory.md)
- [**10.4** Quantization: scalar, product, binary; effect on accuracy and cost](QA-10.4-vector-quantization.md)
- [**10.5** Filtered search: pre-filter vs post-filter vs integrated filtering, and why filters can hurt ANN recall](QA-10.5-filtered-vector-search.md)
- [**10.6** Dedicated vector databases vs vector extensions in general-purpose databases vs search engines with vector support](QA-10.6-vector-store-architectures.md)
- [**10.7** Support for hybrid search, multi-vector (late-interaction) data, and sparse vectors](QA-10.7-hybrid-sparse-and-multi-vector-search.md)
- [**10.8** Operations: updates, deletes, replication, sharding, backups](QA-10.8-operating-vector-stores.md)
- [**10.9** Selection checklist for a team starting out](QA-10.9-vector-store-selection-checklist.md)

### Chapter 11: Retrieval Fundamentals

[Chapter 11 guide](QA-11-retrieval-fundamentals.md)

- [**11.1** The query path: embed the query → search → return top-k with scores](QA-11.1-retrieval-query-path.md)
- [**11.2** Choosing k; similarity thresholds; "no good match" detection](QA-11.2-top-k-and-no-good-match.md)
- [**11.3** Diversity: maximal marginal relevance (MMR) and de-duplication](QA-11.3-diversity-and-deduplication.md)
- [**11.4** Metadata filters in the query path](QA-11.4-metadata-filters-in-retrieval.md)
- [**11.5** Returning chunks vs expanding to neighbours or parent sections](QA-11.5-expanding-retrieved-chunks.md)
- [**11.6** Latency budget of the retrieval stage](QA-11.6-retrieval-latency-budget.md)

### Chapter 12: Prompt Construction and Generation

[Chapter 12 guide](QA-12-prompt-construction-and-generation.md)

- [**12.1** Assembling context: ordering, separators, source labels, token budget](QA-12.1-assembling-prompt-context.md)
- [**12.2** Instructing the model to answer only from context, and to say when the context is insufficient](QA-12.2-grounding-and-insufficient-context.md)
- [**12.3** Citations: numbering sources, quote-vs-paraphrase policies, linking back to documents](QA-12.3-citations-and-source-links.md)
- [**12.4** Position effects in long contexts and why placement matters](QA-12.4-position-effects-in-long-contexts.md)
- [**12.5** Multi-turn chat: carrying history without drowning the retrieved evidence](QA-12.5-multi-turn-context.md)
- [**12.6** Output formats: free text, structured JSON, answer + sources](QA-12.6-structured-answer-formats.md)
- [**12.7** Handling conflicting or duplicated passages](QA-12.7-conflicting-and-duplicate-passages.md)
- [**12.8** Streaming answers while retrieval is still finishing](QA-12.8-streaming-with-pending-retrieval.md)
- [**12.9** Using prompt caching to cut cost for stable prefixes](QA-12.9-prompt-caching-for-rag.md)

### Chapter 13: Your First End-to-End RAG System

[Chapter 13 guide](QA-13-your-first-end-to-end-rag-system.md)

- [**13.1** Toy version: a few documents, in-memory search, one prompt](QA-13.1-small-in-memory-rag.md)
- [**13.2** Wiring the pipeline: ingest → chunk → embed → index → retrieve → prompt → generate](QA-13.2-wiring-the-rag-pipeline.md)
- [**13.3** Framework vs no-framework builds; orchestration libraries (LangChain, LlamaIndex, LangGraph, and others — current feature sets to be checked at writing time)](QA-13.3-frameworks-and-orchestration.md)
- [**13.4** A minimal test harness: ten questions with known answers](QA-13.4-ten-question-test-harness.md)
- [**13.5** The first failure autopsy: reading what was retrieved before blaming the model](QA-13.5-first-failure-autopsy.md)
- [**13.6** Where Naive RAG breaks: poor recall, low precision, context fragmentation, multi-hop questions (the motivation for Part 2)](QA-13.6-where-naive-rag-breaks.md)

---

## PART 2: Advanced Retrieval

### Chapter 14: Query Transformation and Routing

[Chapter 14 guide](QA-14-query-transformation-and-routing.md)

- **14.1** [Why user queries are bad search queries: vague, conversational, multi-part](QA-14.1-why-user-queries-are-bad-search-queries.md)
- **14.2** [Query rewriting and conversational query condensation (making a follow-up standalone)](QA-14.2-query-rewriting-and-condensation.md)
- **14.3** [Query expansion and multi-query generation with result fusion](QA-14.3-query-expansion-and-result-fusion.md)
- **14.4** [HyDE (hypothetical document embeddings) and when it helps or hurts](QA-14.4-hypothetical-document-embeddings.md)
- **14.5** [Step-back prompting and query abstraction](QA-14.5-step-back-prompting.md)
- **14.6** [Query decomposition for multi-part and multi-hop questions](QA-14.6-query-decomposition.md)
- **14.7** [Self-querying / text-to-filter: turning natural language into metadata filters](QA-14.7-self-querying.md)
- **14.8** [Routing: which index, which retriever, which source, or no retrieval at all](QA-14.8-routing.md)
- **14.9** [Query-complexity classifiers and lightweight routers](QA-14.9-query-complexity-classifiers.md)
- **14.10** [Cost and latency of query-side LLM calls](QA-14.10-cost-and-latency-of-query-side-calls.md)

### Chapter 15: Sparse, Dense, and Hybrid Retrieval

[Chapter 15 guide](QA-15-sparse-dense-and-hybrid-retrieval.md)

- **15.1** [Sparse lexical retrieval (BM25) vs dense semantic retrieval: complementary failure modes](QA-15.1-sparse-and-dense-failure-modes.md)
- **15.2** [Learned sparse representations: term weighting and expansion (SPLADE)](QA-15.2-learned-sparse-representations.md)
- **15.3** [Hybrid search: running both and merging](QA-15.3-hybrid-search.md)
- **15.4** [Rank fusion: reciprocal rank fusion (RRF), weighted score fusion, score normalization problems](QA-15.4-rank-and-score-fusion.md)
- **15.5** [Tuning the dense/sparse balance](QA-15.5-tuning-the-dense-sparse-balance.md)
- **15.6** [Contextual BM25 (preview of Chapter 18)](QA-15.6-contextual-bm25-preview.md)
- **15.7** [Multi-stage retrieval: wide first stage, narrow later stages](QA-15.7-multi-stage-retrieval.md)
- **15.8** [Evaluating hybrid vs single-method retrieval on your own data](QA-15.8-evaluating-hybrid-retrieval.md)

### Chapter 16: Reranking and Context Refinement

[Chapter 16 guide](QA-16-reranking-and-context-refinement.md)

- **16.1** [Bi-encoder first stage vs cross-encoder reranking: what "jointly attends to query and passage" buys](QA-16.1-bi-encoder-vs-cross-encoder-reranking.md)
- **16.2** [LLM-based rerankers (pointwise, pairwise, listwise)](QA-16.2-llm-based-rerankers.md)
- **16.3** [Typical funnel: retrieve a wide candidate set, rerank to a small final set](QA-16.3-the-retrieval-funnel.md)
- **16.4** [Context filtering and compression: dropping irrelevant sentences, summarizing passages](QA-16.4-context-filtering-and-compression.md)
- **16.5** [Post-retrieval de-duplication and diversification](QA-16.5-deduplication-and-diversification.md)
- **16.6** [Reordering for the generator](QA-16.6-reordering-for-the-generator.md)
- **16.7** [Cost/latency/quality trade-offs and when reranking is not worth it](QA-16.7-when-reranking-is-not-worth-it.md)

### Chapter 17: Late Interaction and Multi-Vector Retrieval

[Chapter 17 guide](QA-17-late-interaction-and-multi-vector-retrieval.md)

- **17.1** [ColBERT: one vector per token, MaxSim scoring, offline document encoding with fine-grained online matching](QA-17.1-colbert-and-maxsim.md)
- **17.2** [Why late interaction sits between bi-encoders and cross-encoders](QA-17.2-between-bi-encoders-and-cross-encoders.md)
- **17.3** [Storage and memory costs; compression and pooling tricks](QA-17.3-storage-compression-and-pooling.md)
- **17.4** [Vector-database support challenges for multi-vector data](QA-17.4-multi-vector-database-support.md)
- **17.5** [Two-stage designs: cheap single-vector first stage, late-interaction second stage](QA-17.5-two-stage-late-interaction.md)
- **17.6** [Extending late interaction to images and pages (preview of Chapter 22)](QA-17.6-late-interaction-for-pages.md)

### Chapter 18: Contextual Retrieval

[Chapter 18 guide](QA-18-contextual-retrieval.md)

- **18.1** [The problem: a chunk that does not say which company, product, or time period it belongs to](QA-18.1-chunks-that-lost-their-owner.md)
- **18.2** [Contextual Embeddings: a short, LLM-generated, chunk-specific preamble (on the order of tens of tokens) prepended before embedding](QA-18.2-contextual-embeddings.md)
- **18.3** [Contextual BM25: the same preamble used when building the keyword index](QA-18.3-contextual-bm25.md)
- **18.4** [Published results: retrieval failure reduced by 35% (embeddings only), 49% (with BM25), 67% (with reranking added) in Anthropic's reported tests](QA-18.4-reading-the-published-results.md)
- **18.5** [Using prompt caching to make per-chunk context generation affordable](QA-18.5-prompt-caching-for-context-generation.md)
- **18.6** [Implementation considerations: chunk boundaries, embedding model choice, custom context prompts, number of chunks passed to the generator](QA-18.6-implementation-considerations.md)
- **18.7** [When a simple long prompt is better than building an index](QA-18.7-when-a-long-prompt-is-better.md)
- **18.8** [Comparison with chunk summaries, titles, and hypothetical-question indexing](QA-18.8-titles-summaries-and-questions.md)

### Chapter 19: Hierarchical, Tree-Based, and Multi-Granularity Retrieval

[Chapter 19 guide](QA-19-hierarchical-retrieval.md)

- **19.1** [Small-to-big / parent-document retrieval](QA-19.1-small-to-big-retrieval.md)
- **19.2** [Multi-level indexes: document summaries → section summaries → chunks](QA-19.2-multi-level-indexes.md)
- **19.3** [Tree-structured retrieval (RAPTOR-style recursive summarization)](QA-19.3-raptor-tree-retrieval.md)
- **19.4** [Document-structure-aware navigation (headings, tables of contents)](QA-19.4-structure-aware-navigation.md)
- **19.5** [Choosing granularity per query type](QA-19.5-choosing-granularity.md)
- **19.6** [Index-time cost vs query-time benefit](QA-19.6-index-cost-versus-query-benefit.md)

### Chapter 20: Structured Data, Tables, and Multi-Source Retrieval

[Chapter 20 guide](QA-20-structured-data-tables-and-multi-source-retrieval.md)

- **20.1** [Retrieval over relational data: text-to-SQL as a retriever](QA-20.1-text-to-sql-as-a-retriever.md)
- **20.2** [Tables inside documents: serialization choices, row/column retrieval](QA-20.2-tables-inside-documents.md)
- **20.3** [Knowledge bases, APIs, and search engines as heterogeneous sources](QA-20.3-heterogeneous-sources.md)
- **20.4** [Source routing and federated retrieval; merging results from different systems](QA-20.4-source-routing-and-federated-retrieval.md)
- **20.5** [Combining structured and unstructured evidence in one answer](QA-20.5-combining-structured-and-unstructured-evidence.md)
- **20.6** [Guardrails for generated queries (read-only access, validation, timeouts)](QA-20.6-guardrails-for-generated-queries.md)

### Chapter 21: GraphRAG

[Chapter 21 guide](QA-21-graphrag.md)

- **21.1** [Why flat chunk retrieval struggles: relationships across documents, global "what are the main themes?" questions, multi-hop reasoning](QA-21.1-why-flat-retrieval-struggles.md)
- **21.2** [The three-stage workflow: Graph-Based Indexing → Graph-Guided Retrieval → Graph-Enhanced Generation](QA-21.2-the-three-stage-workflow.md)
- **21.3** [Building graphs from text: entity and relation extraction, triples, deduplication/entity resolution](QA-21.3-building-graphs-from-text.md)
- **21.4** [Graph structures: knowledge graphs, document graphs, hierarchical/community graphs](QA-21.4-graph-structures.md)
- **21.5** [Community detection and community summaries for query-focused summarization](QA-21.5-community-detection-and-summaries.md)
- **21.6** [Retrieval over graphs: entity linking, neighbourhood expansion, path and subgraph retrieval, graph traversal, embedding-based matching, graph neural network encoders](QA-21.6-retrieval-over-graphs.md)
- **21.7** [Integrating graph evidence into prompts: serializing nodes, triples, paths, subgraphs](QA-21.7-graph-evidence-in-prompts.md)
- **21.8** [Graph databases and query languages (what to review when writing)](QA-21.8-graph-databases-and-query-languages.md)
- **21.9** [Domain-specific GraphRAG (biomedical, enterprise, scientific)](QA-21.9-domain-specific-graphrag.md)
- **21.10** [Costs: LLM calls at indexing time, graph maintenance, update difficulty](QA-21.10-costs.md)
- **21.11** [Benchmarks and when GraphRAG is overkill](QA-21.11-benchmarks-and-overkill.md)

### Chapter 22: Multimodal RAG

[Chapter 22 guide](QA-22-multimodal-rag.md)

- **22.1** [Documents are visual: tables, figures, layout, fonts](QA-22.1-documents-are-visual.md)
- **22.2** [Pipeline approach: OCR + layout parsing + captioning, then text retrieval](QA-22.2-the-pipeline-approach.md)
- **22.3** [Vision-language approach: embedding page images directly (ColPali-style multi-vector page embeddings; the ViDoRe benchmark)](QA-22.3-the-vision-language-approach.md)
- **22.4** [Cross-modal embeddings (CLIP-style) for image, audio, and text in one space](QA-22.4-cross-modal-embeddings.md)
- **22.5** [Retrieval for images, charts, video, audio, and code](QA-22.5-images-charts-video-audio-and-code.md)
- **22.6** [Passing images to multimodal generators; grounding answers in figures](QA-22.6-passing-images-to-generators.md)
- **22.7** [Indexing cost, storage, latency](QA-22.7-indexing-cost-storage-and-latency.md)
- **22.8** [Security: multimodal embedding poisoning (preview of Chapter 51)](QA-22.8-multimodal-poisoning.md)

### Chapter 23: Long Context, Memory, and RAG Together

[Chapter 23 guide](QA-23-long-context-memory-and-rag.md)

- **23.1** [RAG vs long-context prompting: accuracy, cost, latency, and where each wins](QA-23.1-rag-vs-long-context.md)
- **23.2** [Routing between RAG and long context based on model confidence (self-route style)](QA-23.2-self-routing.md)
- **23.3** [Context compression and selective inclusion](QA-23.3-compression-and-selective-inclusion.md)
- **23.4** ["Retrieve well, then decide how much context the model needs"](QA-23.4-retrieve-then-decide-how-much.md)
- **23.5** [Caching strategies when documents are stable](QA-23.5-caching-stable-documents.md)
- **23.6** [Conversation memory vs document retrieval](QA-23.6-conversation-memory-vs-documents.md)

---

## PART 3: Generation, Reasoning, and Training

### Chapter 24: Grounding, Citations, and Attribution

[Chapter 24 guide](QA-24-grounding-citations-and-attribution.md)

- **24.1** [Faithfulness (supported by context) vs correctness (true in the world): they are different](QA-24.1-faithfulness-vs-correctness.md)
- **24.2** [Attribution methods: inline citations, quote extraction, sentence-level source links](QA-24.2-attribution-methods.md)
- **24.3** [Citation precision and recall](QA-24.3-citation-precision-and-recall.md)
- **24.4** [Post-hoc verification of answers against retrieved evidence](QA-24.4-post-hoc-verification.md)
- **24.5** [Abstention: when to say "I don't know"](QA-24.5-abstention.md)
- **24.6** [Designing UIs that let users verify sources](QA-24.6-verification-interfaces.md)

### Chapter 25: Self-Reflective and Corrective RAG

- **25.1** Self-RAG: reflection tokens deciding whether to retrieve, whether passages are relevant, whether the output is supported
- **25.2** CRAG (Corrective RAG): a lightweight retrieval evaluator that triggers query rewriting or web search when retrieval is poor
- **25.3** FLARE-style active retrieval: generation probabilities as retrieval triggers
- **25.4** Adaptive-RAG: routing by query complexity among no-retrieval, single-step, and multi-step strategies
- **25.5** Loop-based, route-based, tree-based, and hybrid-modular designs
- **25.6** Cost and latency of reflection loops; bounding the number of iterations

### Chapter 26: Reasoning-Augmented Retrieval

- **26.1** Interleaving thinking and searching: iterative and multi-hop retrieval
- **26.2** Prompt-based approaches (ReAct, Self-Ask) and function-calling approaches
- **26.3** Retrieval inside the reasoning trace (Search-o1 style)
- **26.4** Reinforcement-learning-trained search behaviour (Search-R1, R1-Searcher, ReSearch, DeepResearcher)
- **26.5** Self-evaluation steps that judge whether evidence is sufficient
- **26.6** Tree-search approaches (MCTS-RAG)
- **26.7** Predefined reasoning vs agentic reasoning: a taxonomy
- **26.8** Test-time scaling and what it means for retrieval budgets

### Chapter 27: Training and Adapting Models for RAG

- **27.1** Retrieval-augmented language models: joint training of retriever and generator
- **27.2** Fine-tuning the generator to use context faithfully and ignore distractors
- **27.3** Fine-tuning retrievers and embedders: hard-negative mining, synthetic training pairs
- **27.4** Fine-tuning vs RAG for adding knowledge: risks when new knowledge conflicts with existing knowledge
- **27.5** Preference tuning for citation behaviour and abstention
- **27.6** Data-centric view of agentic RAG: collecting trajectories, task formulation, evaluation data, training-data enhancement

### Chapter 28: Handling Noisy, Conflicting, and Missing Evidence

- **28.1** Imperfect retrieval and knowledge conflicts between context and model memory (Astute RAG-style ideas)
- **28.2** Contradictory sources and temporal conflicts (old vs new documents)
- **28.3** Irrelevant context that degrades answers
- **28.4** Prompt strategies for conflict reporting rather than silent choice
- **28.5** Robustness testing: inject distractors, remove the gold passage, measure behaviour
- **28.6** Fallback behaviour when retrieval returns nothing

---

## PART 4: Agentic RAG

### Chapter 29: Agent Fundamentals for RAG

- **29.1** What makes a system "agentic": autonomy, tool use, iteration
- **29.2** The four design patterns: reflection, planning, tool use, multi-agent collaboration
- **29.3** Function calling: how a model chooses to call a retrieval tool
- **29.4** The agent loop: plan → act → observe → decide
- **29.5** State, scratchpads, and termination conditions
- **29.6** Failure modes: infinite loops, tool misuse, runaway cost

### Chapter 30: Agentic RAG Architectures

- **30.1** Single-agent router architecture
- **30.2** Multi-agent systems: retrieval agent, analysis agent, synthesis agent
- **30.3** Hierarchical agents and supervisors
- **30.4** Corrective, adaptive, and graph-based agentic workflows
- **30.5** Workflow graphs and orchestration frameworks (LangGraph and similar; check current state when writing)
- **30.6** Comparing agentic frameworks on controllability, observability, cost
- **30.7** When a fixed pipeline beats an agent

### Chapter 31: Search as a Tool and Deep-Research Systems

- **31.1** Web search engines and APIs as retrievers
- **31.2** Iterative browsing, reading, note-taking, and citation collection
- **31.3** Query planning across many sub-questions
- **31.4** Evaluating sources, de-duplicating, and handling paywalls and unreliable pages
- **31.5** Long-running research tasks: budgets, checkpoints, resumability
- **31.6** Reporting with citations

### Chapter 32: Retrieval Exposed as Tools and Protocols

- **32.1** Designing a retrieval tool interface: inputs, outputs, errors, pagination
- **32.2** Tool descriptions that help models choose correctly
- **32.3** Tool-protocol standards such as the Model Context Protocol (MCP) and what they standardize
- **32.4** Permissions and identity when an agent calls retrieval on a user's behalf
- **32.5** Auditing tool calls

### Chapter 33: Memory for Agents

- **33.1** Short-term vs long-term memory; episodic vs semantic memory
- **33.2** Memory as retrieval: writing, indexing, recalling
- **33.3** Memory vs document RAG: where the boundary is
- **33.4** Memory poisoning and context poisoning risks
- **33.5** Forgetting, summarization, and memory hygiene

---

## PART 5: Evaluation

### Chapter 34: Evaluation Fundamentals

- **34.1** Why RAG evaluation is harder than evaluating a retriever or an LLM alone
- **34.2** Three levels: retrieval component, generation component, whole system
- **34.3** The pipeline phases (indexing, search, prompting, inference) and where each can fail
- **34.4** Offline vs online evaluation; reference-based vs reference-free
- **34.5** Retrieval metrics alone can mislead: relevance to the query is not the same as usefulness to the generator
- **34.6** Setting quality goals before building

### Chapter 35: Retrieval Metrics

- **35.1** Precision@k, Recall@k, hit rate
- **35.2** Mean reciprocal rank (MRR), mean average precision
- **35.3** NDCG and graded relevance
- **35.4** Failure rate of top-k retrieval (as reported in contextual-retrieval experiments)
- **35.5** Classic benchmark families: TREC, MS MARCO, BEIR
- **35.6** Utility-based retrieval evaluation (does the retrieved document help the generator?)

### Chapter 36: Generation Metrics

- **36.1** Faithfulness / groundedness
- **36.2** Answer relevance
- **36.3** Answer correctness vs faithfulness (an answer can be faithful to wrong context)
- **36.4** Citation precision and recall
- **36.5** Completeness, conciseness, tone, safety
- **36.6** Exact match and F1 for short-answer tasks; limits of n-gram overlap metrics for long answers

### Chapter 37: RAGAS, ARES, and LLM-as-Judge

- **37.1** The RAG triad: faithfulness, answer relevance, context relevance
- **37.2** RAGAS metrics: faithfulness, answer relevancy, context precision, context recall, answer correctness; reference-free vs reference-needed
- **37.3** Claim-extraction method for faithfulness
- **37.4** ARES and its multi-stage pipeline
- **37.5** Building and calibrating LLM judges: rubrics, position bias, verbosity bias, self-preference, agreement with human labels
- **37.6** API changes across versions of evaluation libraries: pin versions
- **37.7** Interpreting numbers: what a 0.8 does and does not tell you

### Chapter 38: Building Evaluation Datasets

- **38.1** Golden question sets: sourcing from real users, SMEs, support logs
- **38.2** Synthetic question generation and its biases
- **38.3** Annotating relevant passages and reference answers
- **38.4** Coverage: question types (lookup, multi-hop, comparative, numeric, unanswerable)
- **38.5** Public benchmarks: BEIR, ViDoRe, UltraDomain, CRUD, RAG routing benchmarks, long-memory benchmarks
- **38.6** Data leakage and contamination
- **38.7** Keeping datasets fresh

### Chapter 39: Debugging RAG Failures

- **39.1** Failure-point taxonomy: missing content, missed top-ranked documents, not in context, not extracted, wrong format, incorrect specificity, incomplete answers `[Unverified]` (confirm the exact seven failure points from the source paper before finalizing)
- **39.2** Reading traces: query → retrieved chunks → prompt → answer
- **39.3** Separating retrieval failures from generation failures
- **39.4** Systematic ablation: add contextual embeddings, then BM25, then reranking, and measure each step
- **39.5** Error analysis workflow and failure tagging
- **39.6** Common root causes: parsing errors, bad chunks, wrong filters, stale index, prompt truncation

### Chapter 40: Continuous Evaluation and Online Experiments

- **40.1** Regression suites and CI gates for prompts, models, and indexes
- **40.2** Shadow traffic and A/B tests
- **40.3** User feedback signals: thumbs, edits, follow-up questions, abandonment
- **40.4** Drift monitoring: data drift, query drift, model drift
- **40.5** Evaluation cost control
- **40.6** Human review loops

---

## PART 6: Production Engineering

### Chapter 41: System Architecture and Latency

- **41.1** Two paths: offline ingestion pipeline and online query pipeline
- **41.2** Component diagram of a production RAG service
- **41.3** Latency budget by stage (query rewrite, retrieval, rerank, generation)
- **41.4** Parallelism, streaming, and early return
- **41.5** Caching layers: embedding cache, retrieval cache, semantic cache for LLM calls, prompt caching
- **41.6** Resilience: timeouts, retries with backoff, circuit breakers, fallbacks, graceful degradation when retrieval or the model is down

### Chapter 42: Scaling the Index and the Pipeline

- **42.1** Corpus growth: millions to billions of chunks
- **42.2** Sharding, replication, quantization, tiered storage
- **42.3** Batch embedding pipelines and backfills
- **42.4** Cost modelling: embedding, storage, query, generation
- **42.5** Re-indexing and zero-downtime index swaps
- **42.6** Capacity planning and load testing

### Chapter 43: Data Freshness and Lifecycle

- **43.1** Incremental updates and change data capture from source systems
- **43.2** Staleness detection and TTLs
- **43.3** Deletion: removing a document's chunks, embeddings, caches, and derived summaries
- **43.4** Versioned corpora and point-in-time answers
- **43.5** Handling duplicates and superseded documents
- **43.6** Data lineage and audit

### Chapter 44: Access Control and Multi-Tenancy

- **44.1** Permission-aware retrieval: filtering before the model ever sees text
- **44.2** Mapping source-system ACLs into index metadata; keeping them in sync
- **44.3** Tenant isolation models for vector data (shared index with filters, namespace per tenant, index per tenant)
- **44.4** Identity propagation: the user's entitlements vs the agent's technical access
- **44.5** Noisy-neighbour effects on shared indexes
- **44.6** Testing for leakage across tenants

### Chapter 45: Observability

- **45.1** Traces across retrieval and generation steps; spans for each tool call
- **45.2** Metrics: latency percentiles, token usage, cost per query, retrieval hit rates, empty-result rate
- **45.3** Logging inputs and outputs safely (PII-aware)
- **45.4** Quality dashboards fed by online evaluators
- **45.5** Alerting on symptoms vs causes
- **45.6** Replaying production queries against new versions

### Chapter 46: Cost and Model Selection

- **46.1** Token economics: where the money goes in a RAG request
- **46.2** Small vs large models per stage (rewrite, rerank, generate)
- **46.3** Model routing by query difficulty
- **46.4** Context-size discipline: sending fewer, better chunks
- **46.5** Prompt caching and batch APIs
- **46.6** Self-hosting vs hosted APIs
- **46.7** Comparing long-context and RAG costs for your workload

### Chapter 47: Deployment and Operations

- **47.1** Versioning everything: prompts, chunking configs, embedding models, indexes, evaluators
- **47.2** CI/CD for RAG: evaluation as a release gate
- **47.3** Rollout strategies: canary, blue-green, shadow
- **47.4** Feature flags for retrieval strategies
- **47.5** Incident response for quality incidents (wrong answers at scale)
- **47.6** Runbooks and on-call for AI services

### Chapter 48: User Experience and Product Integration

- **48.1** Chat, search, and hybrid interfaces
- **48.2** Showing sources, snippets, and confidence
- **48.3** Feedback capture and correction flows
- **48.4** Handling follow-ups, clarifying questions, and ambiguous queries
- **48.5** Enterprise integration with document stores, messaging tools, and ticketing systems
- **48.6** Setting expectations: what the assistant can and cannot see

---

## PART 7: Security, Privacy, and Safety

### Chapter 49: The RAG Threat Model

- **49.1** Three layers of risk: data layer, model layer, identity layer
- **49.2** Retrieval as an authorized path for untrusted content to reach the model
- **49.3** The embedding layer as part of the trust boundary
- **49.4** Mapping RAG risks to the OWASP Top 10 for LLM Applications (note: Vector and Embedding Weaknesses is LLM08 in the 2025 list and LLM09 in the 2026 list; verify the current numbering when citing)
- **49.5** MITRE ATLAS technique for RAG poisoning
- **49.6** Threat-modelling worksheet for a RAG system

### Chapter 50: Indirect Prompt Injection and Output Handling

- **50.1** Direct vs indirect prompt injection; payloads hidden in retrieved documents
- **50.2** How one poisoned document can affect every user whose query retrieves it
- **50.3** Layered defenses: ingestion screening, instruction/data separation, output validation, least-privilege tools
- **50.4** Improper output handling downstream (rendering, code execution, tool arguments)
- **50.5** Excessive agency in agentic RAG
- **50.6** Testing with red-team documents

### Chapter 51: Poisoning, Leakage, and Embedding-Space Attacks

- **51.1** Knowledge-base poisoning and sentinel-style detection testing
- **51.2** Retrieval jamming and other attacks that exploit embedding geometry
- **51.3** Embedding inversion: recovering text from vectors
- **51.4** Cross-user and cross-tenant leakage in shared vector stores
- **51.5** Multimodal embedding poisoning
- **51.6** Memory and context poisoning in agent memory
- **51.7** Source validation, integrity audits, and trusted-source allow-lists

### Chapter 52: Privacy, Compliance, and Data Governance

- **52.1** PII detection and redaction at ingestion and at output
- **52.2** Data residency and cross-border processing
- **52.3** Retention, deletion requests, and the "right to be forgotten" across vectors, caches, logs, and backups
- **52.4** Privacy-preserving retrieval mechanisms
- **52.5** Audit trails and provenance
- **52.6** Regulatory considerations by sector `[Unverified]` (confirm specific regulations per jurisdiction when writing)

### Chapter 53: Guardrails and Responsible RAG

- **53.1** Hallucination mitigation as a system property
- **53.2** Content safety filters on inputs, retrieved text, and outputs
- **53.3** Refusal and escalation policies
- **53.4** Human-in-the-loop for high-stakes domains
- **53.5** Red teaming and adversarial evaluation
- **53.6** Documenting limits and known failure modes

---

## PART 8: Applications and Tooling

### Chapter 54: Application Domains

- **54.1** Enterprise knowledge assistants and document processing
- **54.2** Customer support and help-desk automation
- **54.3** Code search and codebase question answering
- **54.4** Legal and compliance research
- **54.5** Healthcare and life-science literature
- **54.6** Finance and market research
- **54.7** Education and tutoring
- **54.8** Scientific question answering
- **54.9** E-commerce and product search
- **54.10** Time-series and analytics assistants
- **54.11** For each: typical data, typical failure modes, typical evaluation approach

### Chapter 55: Tooling Landscape and Build vs Buy

- **55.1** Orchestration frameworks, vector stores, rerankers, embedding providers, parsers, evaluation libraries, observability tools
- **55.2** Managed RAG services vs assembling components
- **55.3** Lock-in, portability, and exit costs
- **55.4** How to evaluate a tool: quick bake-off protocol on your own data
- **55.5** Keeping a tool inventory current (this landscape changes quickly; verify at reading time)

---

## PART 9: Frontier and Research Landscape

### Chapter 56: Taxonomies and Surveys

- **56.1** Naive / Advanced / Modular RAG progression
- **56.2** Pipeline-stage taxonomy: pre-retrieval, retrieval, post-retrieval, generation
- **56.3** Four-axis taxonomy: efficiency, robustness and security, interactivity, reasoning
- **56.4** Five retrieval paradigms: sparse lexical, structured data, dense semantic, graph-enhanced, agentic
- **56.5** Agentic RAG taxonomies and data lifecycle view
- **56.6** Using surveys to find gaps and avoid reinventing work

### Chapter 57: Emerging Directions

- **57.1** Reasoning-agentic RAG and reinforcement-learned search
- **57.2** Multimodal and agentic RAG combined
- **57.3** Efficiency: cheaper indexing, smaller retrievers, compressed vectors
- **57.4** Robustness and defense
- **57.5** Personalization and user-driven retrieval
- **57.6** Privacy-preserving and on-device RAG `[Unverified]` (confirm current state when writing)
- **57.7** Better benchmarks and evaluation standards
- **57.8** Open problems listed in recent surveys

### Chapter 58: Staying Current

- **58.1** Reading a RAG paper: claims, datasets, baselines, ablations, costs
- **58.2** Where new work appears (preprint servers, NLP and IR conferences, engineering blogs)
- **58.3** Reproducing a result on a small scale
- **58.4** Building a personal evaluation harness that lets you test new ideas in an afternoon

---

## PART 10: Capstone

### Chapter 59: Putting It All Together

- **59.1** Requirements and success metrics for a real corpus
- **59.2** Ingestion, chunking, enrichment, and indexing decisions with written trade-offs
- **59.3** Hybrid retrieval, reranking, and optional graph or multimodal extensions
- **59.4** Generation with citations and abstention
- **59.5** Evaluation set, metrics, ablation report
- **59.6** Security review: access control, injection, poisoning, privacy
- **59.7** Deployment, observability, cost report, and operations plan
- **59.8** Final review against decisions made in earlier chapters

---

## PART 11: Question Banks

> Each bank follows the same layout as the Backend Engineering TOC: categories with numbered questions. Chapter 60 is complete (100 questions). Chapter 65 (scenario-based debugging) is complete (52 scenarios). Chapters 61–64 currently show their category outlines and will be filled in one bank at a time.

### Chapter 60: Question Bank, Basic (100 Questions)

#### LLM and Prompt Basics

1. What is a large language model, and what does it do at each step of generating text?
2. What is a token, and why do tokens matter more than words for cost and limits?
3. What is a context window, and what competes for space inside it?
4. What is the difference between parametric and non-parametric knowledge?
5. What is a hallucination, and why does it happen?
6. Why can't a base model answer questions about your company's private documents?
7. What is a knowledge cutoff, and how does it cause stale answers?
8. What are the system, user, and assistant roles in a chat prompt?
9. What does temperature control, and would you set it high or low for a factual RAG answer?
10. What is few-shot prompting?
11. What is structured output, and why is it useful inside a pipeline?
12. What is tool (function) calling?
13. What is streaming, and what is time to first token?
14. What is prompt caching, and why does it lower cost?
15. What is the difference between a hosted API model and an open-weight model?

#### Search and Embeddings Basics

1. What is the retrieval problem? Define corpus, query, and relevance.
2. What is an inverted index?
3. What are tokenization, stemming, and lemmatization?
4. What is TF-IDF?
5. How does BM25 improve on TF-IDF?
6. What are precision and recall in search?
7. What does top-k retrieval mean?
8. When does keyword search beat semantic search?
9. What is an embedding?
10. What does it mean that similar meanings are "close" in vector space?
11. What is cosine similarity?
12. How do cosine similarity, dot product, and Euclidean distance differ?
13. What is the difference between a bi-encoder and a cross-encoder?
14. What is embedding dimensionality, and what does a larger one cost?
15. Why might an embedding model perform poorly on your domain's data?

#### The Core RAG Pipeline

1. What is RAG in one sentence?
2. Which problems of plain LLMs does RAG address?
3. What is the difference between RAG and fine-tuning?
4. What is the difference between RAG and long-context prompting?
5. What are the stages of a basic RAG pipeline, in order?
6. What is the difference between the offline indexing path and the online query path?
7. What is ingestion, and which file types cause the most trouble?
8. Why does parsing quality matter so much?
9. What is chunking, and why is it needed?
10. What is the difference between fixed-size and recursive chunking?
11. What is chunk overlap, and what problem does it address?
12. What goes wrong when chunks are too small? Too large?
13. Which metadata should be stored with each chunk?
14. Why should the query and the chunks be embedded with the same model?
15. What happens after the query has been embedded?
16. What is metadata filtering in retrieval?
17. How do you choose k?
18. How is retrieved text assembled into a prompt?
19. How do you tell the model to answer only from the supplied context?
20. How do citations work in a RAG answer?
21. What should the system do when no relevant document is found?
22. Why do follow-up questions in a multi-turn chat complicate retrieval?
23. What are Naive, Advanced, and Modular RAG?
24. When should you not use RAG?
25. When a RAG answer is wrong, what is the first thing you check?

#### Vector Stores and Similarity Search

1. What is a vector database?
2. Why not just scan every vector? When is brute-force search acceptable?
3. What is approximate nearest-neighbour (ANN) search, and what trade-off does it make?
4. What is HNSW, at a high level?
5. What is an IVF index, at a high level?
6. What is quantization in vector search, and why is it used?
7. What does "recall" mean for an ANN index?
8. What is the recall–latency–memory trade-off?
9. What is the difference between pre-filtering and post-filtering?
10. When would you pick a dedicated vector database over a vector extension in an existing database?
11. How are documents updated or deleted in a vector store?
12. What is hybrid search, and why does vector-only search fall short?
13. What is reciprocal rank fusion?
14. What is reranking, and where does it sit in the pipeline?
15. Why does changing the embedding model force you to re-embed the whole corpus?

#### Basic Evaluation

1. Why evaluate retrieval and generation separately?
2. What are Precision@k and Recall@k?
3. What is hit rate?
4. What is mean reciprocal rank (MRR)?
5. What does NDCG measure, at a high level?
6. What is faithfulness?
7. What is the difference between faithfulness and correctness?
8. What is answer relevance?
9. What are context precision and context recall in RAGAS?
10. What is a golden question set, and how would you build a first one with ten questions?
11. What is LLM-as-a-judge, and what is one risk of using it?
12. Why include unanswerable questions in a test set?
13. What is a regression test in a RAG project?
14. What are public retrieval benchmarks such as BEIR and MS MARCO used for?
15. Why is a single average score not enough?

#### Basic Security

1. What is prompt injection?
2. What is the difference between direct and indirect prompt injection?
3. Why should retrieved text be treated as untrusted input?
4. What is knowledge-base poisoning?
5. Why must access control be applied at retrieval time rather than only in the prompt?
6. What is cross-tenant data leakage?
7. What is PII, and where can it leak in a RAG system?
8. What is embedding inversion, at a basic level?
9. What does the principle of least privilege mean for RAG tools and agents?
10. Why must you be careful when logging prompts and answers?
11. What must happen when a user asks for their data to be deleted?
12. What is system prompt leakage?
13. What is excessive agency?
14. Where does the OWASP Top 10 for LLM Applications fit, and which category covers vector and embedding weaknesses?
15. Which simple guardrails would you add to a first RAG chatbot?

### Chapter 61: Question Bank, Medium

- Chunking and metadata design
- Hybrid search, rank fusion, reranking
- Query transformation and routing
- Evaluation metrics and datasets
- Caching, latency, access control
- Prompt injection basics

### Chapter 62: Question Bank, Advanced

- ANN internals and quantization trade-offs
- Late interaction, contextual retrieval, hierarchical retrieval
- GraphRAG design
- Multimodal RAG
- Self-reflective, corrective, and reasoning-augmented RAG
- Embedding fine-tuning and joint training
- Poisoning, inversion, and leakage

### Chapter 63: Question Bank, Complex and Thinking

- Debugging scenarios (recall drops, hallucinations with good retrieval, latency spikes, stale answers)
- Trade-off decisions (RAG vs fine-tuning vs long context, GraphRAG vs vector RAG, agent vs pipeline)
- Scaling and migration scenarios (re-embedding, index swaps, multi-tenant growth)
- Data and consistency puzzles (deletion across derived data, conflicting sources)
- Security thought experiments
- Engineering judgement and cost reduction

### Chapter 64: Question Bank, Famous Interview Questions

- Core concepts asked in interviews
- Retrieval and evaluation questions
- System design problems involving RAG (enterprise assistant, customer-support bot, code assistant, document Q&A at scale, deep-research agent, multimodal document search)
- Behavioural and incident questions


### Chapter 65: Question Bank, Scenario-Based Debugging (52 Scenarios)

> **How to answer every scenario below:** (a) list the most likely root causes in ranked order, (b) say how you would confirm each one with evidence (logs, traces, a test query, a metric), (c) give the fix, and (d) name at least one alternative fix and its trade-off. All numbers and systems are made up for practice.

#### Ingestion and Parsing

1. **The stale price list.** A support bot keeps quoting last year's prices from a pricing PDF, even though the new PDF was uploaded two weeks ago. Both versions sit in the index and nothing in the metadata says which is newer. Debug it.
2. **The silent scans.** Scanned contracts were ingested with no errors, yet searching for "termination clause" never returns them. When you inspect the stored chunks for these files, the text fields are empty. Debug it.
3. **The wrong region.** Asked "What was Q3 revenue in Europe?", the bot retrieves the correct page of an annual report but answers with the Asia figure. The source is a table. Debug it.
4. **The two-column mix-up.** Answers drawn from two-column research papers blend sentences from the left and right columns, and the retrieved chunks read like garbled prose. Debug it.
5. **The cookie banner answers.** After a website crawl, many different questions return chunks like "Accept all cookies" and "Subscribe to our newsletter" among the top results. Debug it.

#### Chunking

1. **Half a procedure.** Asked "What are the steps to reset the device?", the bot lists only steps 1 and 2. The index uses 100-token chunks. Debug it.
2. **The buried answer.** Chunks are 1,500 tokens. The right chunk is retrieved, but the model answers incorrectly because the key sentence sits in the middle of a long block of unrelated text. Debug it.
3. **Which company?** An index holds filings from twenty companies. The question "How much did revenue grow?" returns growth figures for the wrong company because the best-matching chunk says only "Revenue grew 3% over the previous quarter." Debug it.
4. **The cut-off function.** A code-assistant RAG answers questions about a repository, but it invents the ending of long functions. You find that functions were split mid-body. Debug it.
5. **Five copies of one fact.** With 50% chunk overlap, the top 5 results are near-identical chunks and only one distinct fact reaches the model. Debug it.

#### Embeddings and Vector Stores

1. **The exact code that never comes back.** Searching "error code E-4021" returns articles about similar errors but never the page that documents E-4021. Debug it.
2. **The upgrade that broke recall.** A team switched to a newer embedding model and embedded only the new documents with it. Recall on old content collapsed. Debug it.
3. **Hindi in, English out.** Hindi queries retrieve English documents poorly, even for documents that clearly contain the answer. Debug it.
4. **The filter that eats results.** With a tenant filter applied, a search returns only 2 results instead of 10, although that tenant has thousands of chunks. Without the filter, results are fine. Debug it.
5. **The memory bill.** At 50 million chunks the vector store runs out of memory. After enabling aggressive quantization (storing vectors with fewer bits), memory is fine but recall drops noticeably. Debug it.
6. **The invisible new document.** Newly ingested documents take about ten minutes to show up in search, and a few never appear. Debug it.
7. **The ghost document.** A user deleted a file yesterday, yet the bot still quotes it. Debug it.

#### Retrieval, Hybrid Search, and Reranking

1. **The keyword bully.** After adding keyword search (BM25) next to vector search, the two raw scores were simply added together. Results are now dominated by keyword matches. Debug it.
2. **The reranker that made things worse.** Adding a reranker improved long queries but hurt short ones. You learn that the reranker truncates each passage at 512 tokens. Debug it.
3. **"And what about its price?"** In a chat, the follow-up question retrieves unrelated chunks, though the first question in the same chat worked well. Debug it.
4. **The missing second hop.** Asked "Who manages the team that built Project Atlas?", the system retrieves Project Atlas documents but never the document naming the manager. Debug it.
5. **High recall, bad answers.** Retrieval finds the right chunk in the top 20 about 95% of the time, yet final answer accuracy is far lower. Only the top 5 chunks are sent to the model. Debug it.
6. **The misrouted question.** A router chooses between an HR index and an engineering index. "What is the vacation policy for engineers?" is sent only to the engineering index and gets no answer. Debug it.
7. **Old beats new.** Three versions of a policy are indexed. The oldest one keeps winning because it is the most "similar" to typical questions. Debug it.

#### Generation and Prompting

1. **Right chunk, wrong answer.** The gold chunk is in the top 3 and still the model answers from its own memory with a different fact. Debug it.
2. **Confident nonsense.** When nothing relevant is retrieved, the bot still produces a fluent, confident answer. Debug it.
3. **The wrong footnote.** Answers cite source [2], but the claim is actually in source [4]. Debug it.
4. **Blended policies.** Retrieved context contains a 2022 and a 2024 version of a policy that disagree. The answer mixes both. Debug it.
5. **The sentence that stops.** Long answers end mid-sentence, and in some requests the last retrieved chunks seem to be missing from the model's view. Debug it.
6. **Turn four decay.** A chat bot answers well for three turns, then quality drops sharply. Debug it.
7. **Broken JSON, sometimes.** The pipeline expects JSON from the model. About 3% of responses are malformed and crash the downstream parser. Debug it.

#### Agentic RAG

1. **The looping researcher.** An agent calls the search tool 14 times with near-identical queries and then hits its token limit. Debug it.
2. **The agent that never searches.** For questions that clearly need the knowledge base, the agent answers from memory and never calls the retrieval tool. Debug it.
3. **Lost in the handoff.** In a multi-agent setup, the final writing agent states the opposite of what the retrieval agent found. Debug it.
4. **The empty-handed tool.** An agent's retrieval tool returns empty results for a user who certainly has data. Logs show the agent passing a malformed filter argument, and the error never reached the model. Debug it.

#### Evaluation

1. **Faithful but wrong.** The evaluation dashboard shows faithfulness at 0.92, yet users report wrong answers. Debug it.
2. **The twenty-question victory.** A prompt change "improved accuracy by 8 points" on a golden set of 20 questions. Debug the conclusion.
3. **The judge likes long answers.** An LLM judge consistently scores longer answers higher, and a new verbose prompt "wins." Debug it.
4. **Too-easy synthetic questions.** Retrieval recall is 98% on questions generated from the chunks themselves, but production users are unhappy. Debug it.

#### Production, Latency, Cost, and Freshness

1. **The nine-second p95.** The p95 latency (the time within which 95 of 100 requests finish) is 9 seconds. The breakdown: embedding 80 ms, vector search 120 ms, reranking 300 ms, generation 7 s. Debug it and decide where to cut.
2. **Cost tripled, traffic didn't.** Monthly cost tripled after launch while traffic grew 20%. Average input tokens per request doubled. Debug it.
3. **Fine in staging, slow in production.** The same pipeline that worked on a 100,000-chunk staging index is slow and less accurate on a production index 100 times larger. Debug it.
4. **The retry storm.** At peak traffic the embedding provider returns HTTP 429 (a "too many requests" response). Your clients retry immediately, and errors get worse. Debug it.
5. **The Monday-morning dip.** Answer quality dips every morning after a nightly re-index. Debug it.
6. **The cache that crossed users.** A semantic cache (reusing answers for similar questions) returned an answer written for an admin to a regular user who asked a similar question. Debug it.
7. **Weeks-old "latest."** Answers about the "latest release" are weeks old although the source updates daily. The sync job shows no errors. Debug it.
8. **One bad file, a stuck queue.** A 400-page PDF makes the ingestion worker run out of memory and restart, and every file behind it waits forever. Debug it.

#### Security and Privacy

1. **The hidden instruction.** A document in the knowledge base contains white-on-white text telling the assistant to send retrieved data to an outside address. An agent with an email tool obeys. Debug it.
2. **Everyone's salary.** An employee asks a harmless-looking question and the bot reveals other people's salaries. The HR documents were indexed with no access control list (the list of who may read each file). Debug it.
3. **Tenant B in tenant A's answer.** A snippet from one customer appears in another customer's answer. Debug it.
4. **The planted wiki page.** After ingesting a public wiki, the bot's product comparisons suddenly favour one vendor. You find a recently edited page with promotional text. Debug it.
5. **The log that holds everything.** A compliance review finds full prompts and retrieved passages, including personal data, in application logs kept for a year. Debug it.

---

## Sources

- Singh et al., "Agentic Retrieval-Augmented Generation: A Survey on Agentic RAG" (arXiv 2501.09136, revised April 2026)
- Anthropic Engineering, "Introducing Contextual Retrieval"
- OWASP GenAI Security Project, "LLM09:2026 Vector and Embedding Weaknesses" (and LLM08:2025 predecessor entry)
- Wu et al., "Retrieval-Augmented Generation for Natural Language Processing: A Survey" (arXiv 2407.13193)

Verified on: 2026-12-16
