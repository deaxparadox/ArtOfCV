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

- What an LLM actually does: next-token prediction, tokens vs words, tokenizers
- Parametric knowledge (what is baked into weights) vs non-parametric knowledge (what is fetched at query time)
- Why models hallucinate, why knowledge goes stale (training cutoff), why private data is invisible to a base model
- Context window: what it is, what fills it (system prompt, history, retrieved text, output), and why "effective" context can be shorter than the advertised one
- Prompts: system vs user vs assistant roles, few-shot examples, instructions that constrain answers to supplied text
- Sampling controls: temperature, top-p, max output tokens, stop sequences
- Structured outputs (JSON mode, schema-constrained decoding) and why RAG pipelines depend on them
- Tool / function calling as the bridge between a model and a retriever
- Streaming, latency components (time to first token vs total), token-based pricing
- Prompt caching: what it is and why it matters for RAG cost
- Model families and sizes: large vs small models, open-weight vs hosted APIs, reasoning models

### Chapter 2: Working with LLM and Data APIs (Language-Agnostic Engineering Basics)

- HTTP APIs, JSON, authentication keys, environment variables and secret handling
- Request lifecycle for a chat/completions call; streaming responses
- Rate limits, retries with exponential backoff and jitter, timeouts, idempotency
- Token counting and budgeting in code
- Schema validation of model outputs (typed models, validation libraries)
- Async and batch calls; concurrency limits
- Notebooks vs scripts vs services; project layout, dependency management, version control for prompts and configs
- Reproducibility: pinning model versions, seeds, logging inputs and outputs

### Chapter 3: Information Retrieval Basics (Search Before Vectors)

- The retrieval problem: corpus, document, query, relevance, ranking
- Tokenization, normalization, stop words, stemming vs lemmatization
- The inverted index: postings lists, how keyword search is fast
- Boolean retrieval, term frequency, inverse document frequency (TF-IDF)
- BM25: why it improves on TF-IDF (term saturation, document length normalization)
- Precision, recall, and the precision-recall trade-off in plain language
- Ranked retrieval vs set retrieval; top-k
- Strengths and blind spots of lexical search (exact IDs and error codes vs synonyms and paraphrase)
- Classic search engines and their role as retrievers inside RAG

### Chapter 4: Embeddings and Vector Space

- From words to vectors: the idea of meaning as geometry
- Evolution: count vectors, word embeddings, sentence/passage embeddings from transformers
- Similarity measures: cosine similarity, dot product, Euclidean distance; normalization and when each is equivalent
- Bi-encoders vs cross-encoders (and why the first retrieves while the second reranks)
- How embedding models are trained: contrastive learning, positive and negative pairs, hard negatives
- Dense vs sparse vs multi-vector representations
- Embedding dimensionality, Matryoshka-style truncation, quantized embeddings
- Multilingual and multimodal embeddings (text, image, audio, code)
- Benchmarks for embedding quality (MTEB and its limits for retrieval-specific behaviour)
- Known limits: out-of-domain drift, negation, numbers, exact identifiers, embedding inversion

### Chapter 5: What RAG Is, and What It Is Not

- The definition: coupling a generator with a non-parametric retrieval module so answers are conditioned on fetched evidence
- The probabilistic view: answer likelihood as a sum over retrieved documents (P(y|x) = Σ P(y|x,d)·P(d|x))
- The three core modules: retriever, (optional) augmentation/organizer, generator
- Origins: retrieval-augmented language models in research (REALM, the original RAG paper, RETRO) and how they differ from today's prompt-based RAG
- Why RAG: factual grounding, freshness, traceability/citations, private data, no retraining for each update
- RAG vs fine-tuning vs long-context prompting vs tool use vs plain search: a decision table
- Paradigm progression: Naive RAG → Advanced RAG (pre-retrieval, retrieval, post-retrieval optimization) → Modular RAG → Graph RAG → Agentic RAG
- The workflow phases: indexing, search/retrieval, prompting/augmentation, generation
- When *not* to use RAG
- Reading the map: how this book's parts line up with the pipeline

---

## PART 1: The Naive RAG Pipeline, Built End to End

### Chapter 6: Data Sources and Ingestion

- Source types: PDFs, HTML/web pages, Office files, wikis, tickets, chat logs, email, code repositories, databases, APIs, audio/video transcripts
- Connectors, crawlers, and sync strategies (full vs incremental)
- Parsing: text-layer extraction vs OCR vs layout-aware parsing; tables, headers/footers, multi-column pages, figures
- Cleaning: boilerplate removal, encoding problems, de-duplication and near-duplicate detection
- Document identity: stable IDs, versions, source URLs, timestamps
- Quality gates: what to reject at the door, ingestion logs, quarantine for bad files
- Why "garbage in, garbage retrieved" is the dominant failure in practice

### Chapter 7: Chunking

- Why chunk at all: embedding input limits, retrieval granularity, noise vs context
- Strategies: fixed-size, recursive/separator-based, sentence-based, token-aware, semantic (breakpoint-based), structure-aware (headings, sections, tables), hierarchical (parent-child), proposition-level, late chunking
- Chunk size and overlap trade-offs; how optimal size depends on dataset and embedding model
- Chunks with lost context: the "which company, which quarter?" problem
- Chunk enrichment: titles, section paths, summaries, generated context (preview of Chapter 18)
- Chunking tables, code, slides, transcripts, and conversational data
- Measuring chunking quality: recall vs wasted tokens
- Common mistakes: blind character cuts, ignoring document structure

### Chapter 8: Metadata, Schema, and Index Design

- What to store with each chunk: text, source, section, page, author, date, language, doc type, version, permissions
- Chunk lineage: chunk → parent section → document
- Metadata for filtering vs metadata for display vs metadata for ranking
- Designing for access patterns: which filters will queries need?
- Handling updates and deletes: chunk IDs, tombstones, re-indexing
- Namespaces, collections, and multi-index layouts

### Chapter 9: Embedding Models in Practice

- Choosing a model: quality, dimension, context length, language coverage, latency, cost, licence
- Hosted API vs open-weight self-hosted models
- Query vs document encoding (asymmetric search, instruction/prefix conventions)
- Batch embedding at scale; caching embeddings; handling rate limits
- Evaluating candidates on *your* data rather than only on public leaderboards
- Domain adaptation and fine-tuning embeddings (preview of Chapter 27)
- Long-context embedders and what they change about chunking
- Model upgrades: why changing the embedding model means re-embedding the corpus, and how to migrate safely

### Chapter 10: Vector Stores and Approximate Nearest-Neighbour Search

- Exact (brute-force) search and why it stops scaling
- ANN index families: graph-based (HNSW), inverted-file (IVF), product quantization, disk-based approaches
- The recall–latency–memory triangle and the tuning knobs that control it
- Quantization: scalar, product, binary; effect on accuracy and cost
- Filtered search: pre-filter vs post-filter vs integrated filtering, and why filters can hurt ANN recall
- Dedicated vector databases vs vector extensions in general-purpose databases vs search engines with vector support
- Support for hybrid search, multi-vector (late-interaction) data, and sparse vectors
- Operations: updates, deletes, replication, sharding, backups
- Selection checklist for a team starting out

### Chapter 11: Retrieval Fundamentals

- The query path: embed the query → search → return top-k with scores
- Choosing k; similarity thresholds; "no good match" detection
- Diversity: maximal marginal relevance (MMR) and de-duplication
- Metadata filters in the query path
- Returning chunks vs expanding to neighbours or parent sections
- Latency budget of the retrieval stage

### Chapter 12: Prompt Construction and Generation

- Assembling context: ordering, separators, source labels, token budget
- Instructing the model to answer only from context, and to say when the context is insufficient
- Citations: numbering sources, quote-vs-paraphrase policies, linking back to documents
- Position effects in long contexts and why placement matters
- Multi-turn chat: carrying history without drowning the retrieved evidence
- Output formats: free text, structured JSON, answer + sources
- Handling conflicting or duplicated passages
- Streaming answers while retrieval is still finishing
- Using prompt caching to cut cost for stable prefixes

### Chapter 13: Your First End-to-End RAG System

- Toy version: a few documents, in-memory search, one prompt
- Wiring the pipeline: ingest → chunk → embed → index → retrieve → prompt → generate
- Framework vs no-framework builds; orchestration libraries (LangChain, LlamaIndex, LangGraph, and others — current feature sets to be checked at writing time)
- A minimal test harness: ten questions with known answers
- The first failure autopsy: reading what was retrieved before blaming the model
- Where Naive RAG breaks: poor recall, low precision, context fragmentation, multi-hop questions (the motivation for Part 2)

---

## PART 2: Advanced Retrieval

### Chapter 14: Query Transformation and Routing

- Why user queries are bad search queries: vague, conversational, multi-part
- Query rewriting and conversational query condensation (making a follow-up standalone)
- Query expansion and multi-query generation with result fusion
- HyDE (hypothetical document embeddings) and when it helps or hurts
- Step-back prompting and query abstraction
- Query decomposition for multi-part and multi-hop questions
- Self-querying / text-to-filter: turning natural language into metadata filters
- Routing: which index, which retriever, which source, or no retrieval at all
- Query-complexity classifiers and lightweight routers
- Cost and latency of query-side LLM calls

### Chapter 15: Sparse, Dense, and Hybrid Retrieval

- Sparse lexical retrieval (BM25) vs dense semantic retrieval: complementary failure modes
- Learned sparse representations `[Unverified]` (verify specific model names when writing the chapter)
- Hybrid search: running both and merging
- Rank fusion: reciprocal rank fusion (RRF), weighted score fusion, score normalization problems
- Tuning the dense/sparse balance
- Contextual BM25 (preview of Chapter 18)
- Multi-stage retrieval: wide first stage, narrow later stages
- Evaluating hybrid vs single-method retrieval on your own data

### Chapter 16: Reranking and Context Refinement

- Bi-encoder first stage vs cross-encoder reranking: what "jointly attends to query and passage" buys
- LLM-based rerankers (pointwise, pairwise, listwise)
- Typical funnel: retrieve a wide candidate set, rerank to a small final set
- Context filtering and compression: dropping irrelevant sentences, summarizing passages
- Post-retrieval de-duplication and diversification
- Reordering for the generator
- Cost/latency/quality trade-offs and when reranking is not worth it

### Chapter 17: Late Interaction and Multi-Vector Retrieval

- ColBERT: one vector per token, MaxSim scoring, offline document encoding with fine-grained online matching
- Why late interaction sits between bi-encoders and cross-encoders
- Storage and memory costs; compression and pooling tricks
- Vector-database support challenges for multi-vector data
- Two-stage designs: cheap single-vector first stage, late-interaction second stage
- Extending late interaction to images and pages (preview of Chapter 22)

### Chapter 18: Contextual Retrieval

- The problem: a chunk that does not say which company, product, or time period it belongs to
- Contextual Embeddings: a short, LLM-generated, chunk-specific preamble (on the order of tens of tokens) prepended before embedding
- Contextual BM25: the same preamble used when building the keyword index
- Published results: retrieval failure reduced by 35% (embeddings only), 49% (with BM25), 67% (with reranking added) in Anthropic's reported tests
- Using prompt caching to make per-chunk context generation affordable
- Implementation considerations: chunk boundaries, embedding model choice, custom context prompts, number of chunks passed to the generator
- When a simple long prompt is better than building an index
- Comparison with chunk summaries, titles, and hypothetical-question indexing

### Chapter 19: Hierarchical, Tree-Based, and Multi-Granularity Retrieval

- Small-to-big / parent-document retrieval
- Multi-level indexes: document summaries → section summaries → chunks
- Tree-structured retrieval (RAPTOR-style recursive summarization)
- Document-structure-aware navigation (headings, tables of contents)
- Choosing granularity per query type
- Index-time cost vs query-time benefit

### Chapter 20: Structured Data, Tables, and Multi-Source Retrieval

- Retrieval over relational data: text-to-SQL as a retriever
- Tables inside documents: serialization choices, row/column retrieval
- Knowledge bases, APIs, and search engines as heterogeneous sources
- Source routing and federated retrieval; merging results from different systems
- Combining structured and unstructured evidence in one answer
- Guardrails for generated queries (read-only access, validation, timeouts)

### Chapter 21: GraphRAG

- Why flat chunk retrieval struggles: relationships across documents, global "what are the main themes?" questions, multi-hop reasoning
- The three-stage workflow: Graph-Based Indexing → Graph-Guided Retrieval → Graph-Enhanced Generation
- Building graphs from text: entity and relation extraction, triples, deduplication/entity resolution
- Graph structures: knowledge graphs, document graphs, hierarchical/community graphs
- Community detection and community summaries for query-focused summarization
- Retrieval over graphs: entity linking, neighbourhood expansion, path and subgraph retrieval, graph traversal, embedding-based matching, graph neural network encoders
- Integrating graph evidence into prompts: serializing nodes, triples, paths, subgraphs
- Graph databases and query languages (what to review when writing)
- Domain-specific GraphRAG (biomedical, enterprise, scientific)
- Costs: LLM calls at indexing time, graph maintenance, update difficulty
- Benchmarks and when GraphRAG is overkill

### Chapter 22: Multimodal RAG

- Documents are visual: tables, figures, layout, fonts
- Pipeline approach: OCR + layout parsing + captioning, then text retrieval
- Vision-language approach: embedding page images directly (ColPali-style multi-vector page embeddings; the ViDoRe benchmark)
- Cross-modal embeddings (CLIP-style) for image, audio, and text in one space
- Retrieval for images, charts, video, audio, and code
- Passing images to multimodal generators; grounding answers in figures
- Indexing cost, storage, latency
- Security: multimodal embedding poisoning (preview of Chapter 51)

### Chapter 23: Long Context, Memory, and RAG Together

- RAG vs long-context prompting: accuracy, cost, latency, and where each wins
- Routing between RAG and long context based on model confidence (self-route style)
- Context compression and selective inclusion
- "Retrieve well, then decide how much context the model needs"
- Caching strategies when documents are stable
- Conversation memory vs document retrieval

---

## PART 3: Generation, Reasoning, and Training

### Chapter 24: Grounding, Citations, and Attribution

- Faithfulness (supported by context) vs correctness (true in the world): they are different
- Attribution methods: inline citations, quote extraction, sentence-level source links
- Citation precision and recall
- Post-hoc verification of answers against retrieved evidence
- Abstention: when to say "I don't know"
- Designing UIs that let users verify sources

### Chapter 25: Self-Reflective and Corrective RAG

- Self-RAG: reflection tokens deciding whether to retrieve, whether passages are relevant, whether the output is supported
- CRAG (Corrective RAG): a lightweight retrieval evaluator that triggers query rewriting or web search when retrieval is poor
- FLARE-style active retrieval: generation probabilities as retrieval triggers
- Adaptive-RAG: routing by query complexity among no-retrieval, single-step, and multi-step strategies
- Loop-based, route-based, tree-based, and hybrid-modular designs
- Cost and latency of reflection loops; bounding the number of iterations

### Chapter 26: Reasoning-Augmented Retrieval

- Interleaving thinking and searching: iterative and multi-hop retrieval
- Prompt-based approaches (ReAct, Self-Ask) and function-calling approaches
- Retrieval inside the reasoning trace (Search-o1 style)
- Reinforcement-learning-trained search behaviour (Search-R1, R1-Searcher, ReSearch, DeepResearcher)
- Self-evaluation steps that judge whether evidence is sufficient
- Tree-search approaches (MCTS-RAG)
- Predefined reasoning vs agentic reasoning: a taxonomy
- Test-time scaling and what it means for retrieval budgets

### Chapter 27: Training and Adapting Models for RAG

- Retrieval-augmented language models: joint training of retriever and generator
- Fine-tuning the generator to use context faithfully and ignore distractors
- Fine-tuning retrievers and embedders: hard-negative mining, synthetic training pairs
- Fine-tuning vs RAG for adding knowledge: risks when new knowledge conflicts with existing knowledge
- Preference tuning for citation behaviour and abstention
- Data-centric view of agentic RAG: collecting trajectories, task formulation, evaluation data, training-data enhancement

### Chapter 28: Handling Noisy, Conflicting, and Missing Evidence

- Imperfect retrieval and knowledge conflicts between context and model memory (Astute RAG-style ideas)
- Contradictory sources and temporal conflicts (old vs new documents)
- Irrelevant context that degrades answers
- Prompt strategies for conflict reporting rather than silent choice
- Robustness testing: inject distractors, remove the gold passage, measure behaviour
- Fallback behaviour when retrieval returns nothing

---

## PART 4: Agentic RAG

### Chapter 29: Agent Fundamentals for RAG

- What makes a system "agentic": autonomy, tool use, iteration
- The four design patterns: reflection, planning, tool use, multi-agent collaboration
- Function calling: how a model chooses to call a retrieval tool
- The agent loop: plan → act → observe → decide
- State, scratchpads, and termination conditions
- Failure modes: infinite loops, tool misuse, runaway cost

### Chapter 30: Agentic RAG Architectures

- Single-agent router architecture
- Multi-agent systems: retrieval agent, analysis agent, synthesis agent
- Hierarchical agents and supervisors
- Corrective, adaptive, and graph-based agentic workflows
- Workflow graphs and orchestration frameworks (LangGraph and similar; check current state when writing)
- Comparing agentic frameworks on controllability, observability, cost
- When a fixed pipeline beats an agent

### Chapter 31: Search as a Tool and Deep-Research Systems

- Web search engines and APIs as retrievers
- Iterative browsing, reading, note-taking, and citation collection
- Query planning across many sub-questions
- Evaluating sources, de-duplicating, and handling paywalls and unreliable pages
- Long-running research tasks: budgets, checkpoints, resumability
- Reporting with citations

### Chapter 32: Retrieval Exposed as Tools and Protocols

- Designing a retrieval tool interface: inputs, outputs, errors, pagination
- Tool descriptions that help models choose correctly
- Tool-protocol standards such as the Model Context Protocol (MCP) and what they standardize
- Permissions and identity when an agent calls retrieval on a user's behalf
- Auditing tool calls

### Chapter 33: Memory for Agents

- Short-term vs long-term memory; episodic vs semantic memory
- Memory as retrieval: writing, indexing, recalling
- Memory vs document RAG: where the boundary is
- Memory poisoning and context poisoning risks
- Forgetting, summarization, and memory hygiene

---

## PART 5: Evaluation

### Chapter 34: Evaluation Fundamentals

- Why RAG evaluation is harder than evaluating a retriever or an LLM alone
- Three levels: retrieval component, generation component, whole system
- The pipeline phases (indexing, search, prompting, inference) and where each can fail
- Offline vs online evaluation; reference-based vs reference-free
- Retrieval metrics alone can mislead: relevance to the query is not the same as usefulness to the generator
- Setting quality goals before building

### Chapter 35: Retrieval Metrics

- Precision@k, Recall@k, hit rate
- Mean reciprocal rank (MRR), mean average precision
- NDCG and graded relevance
- Failure rate of top-k retrieval (as reported in contextual-retrieval experiments)
- Classic benchmark families: TREC, MS MARCO, BEIR
- Utility-based retrieval evaluation (does the retrieved document help the generator?)

### Chapter 36: Generation Metrics

- Faithfulness / groundedness
- Answer relevance
- Answer correctness vs faithfulness (an answer can be faithful to wrong context)
- Citation precision and recall
- Completeness, conciseness, tone, safety
- Exact match and F1 for short-answer tasks; limits of n-gram overlap metrics for long answers

### Chapter 37: RAGAS, ARES, and LLM-as-Judge

- The RAG triad: faithfulness, answer relevance, context relevance
- RAGAS metrics: faithfulness, answer relevancy, context precision, context recall, answer correctness; reference-free vs reference-needed
- Claim-extraction method for faithfulness
- ARES and its multi-stage pipeline
- Building and calibrating LLM judges: rubrics, position bias, verbosity bias, self-preference, agreement with human labels
- API changes across versions of evaluation libraries: pin versions
- Interpreting numbers: what a 0.8 does and does not tell you

### Chapter 38: Building Evaluation Datasets

- Golden question sets: sourcing from real users, SMEs, support logs
- Synthetic question generation and its biases
- Annotating relevant passages and reference answers
- Coverage: question types (lookup, multi-hop, comparative, numeric, unanswerable)
- Public benchmarks: BEIR, ViDoRe, UltraDomain, CRUD, RAG routing benchmarks, long-memory benchmarks
- Data leakage and contamination
- Keeping datasets fresh

### Chapter 39: Debugging RAG Failures

- Failure-point taxonomy: missing content, missed top-ranked documents, not in context, not extracted, wrong format, incorrect specificity, incomplete answers `[Unverified]` (confirm the exact seven failure points from the source paper before finalizing)
- Reading traces: query → retrieved chunks → prompt → answer
- Separating retrieval failures from generation failures
- Systematic ablation: add contextual embeddings, then BM25, then reranking, and measure each step
- Error analysis workflow and failure tagging
- Common root causes: parsing errors, bad chunks, wrong filters, stale index, prompt truncation

### Chapter 40: Continuous Evaluation and Online Experiments

- Regression suites and CI gates for prompts, models, and indexes
- Shadow traffic and A/B tests
- User feedback signals: thumbs, edits, follow-up questions, abandonment
- Drift monitoring: data drift, query drift, model drift
- Evaluation cost control
- Human review loops

---

## PART 6: Production Engineering

### Chapter 41: System Architecture and Latency

- Two paths: offline ingestion pipeline and online query pipeline
- Component diagram of a production RAG service
- Latency budget by stage (query rewrite, retrieval, rerank, generation)
- Parallelism, streaming, and early return
- Caching layers: embedding cache, retrieval cache, semantic cache for LLM calls, prompt caching
- Resilience: timeouts, retries with backoff, circuit breakers, fallbacks, graceful degradation when retrieval or the model is down

### Chapter 42: Scaling the Index and the Pipeline

- Corpus growth: millions to billions of chunks
- Sharding, replication, quantization, tiered storage
- Batch embedding pipelines and backfills
- Cost modelling: embedding, storage, query, generation
- Re-indexing and zero-downtime index swaps
- Capacity planning and load testing

### Chapter 43: Data Freshness and Lifecycle

- Incremental updates and change data capture from source systems
- Staleness detection and TTLs
- Deletion: removing a document's chunks, embeddings, caches, and derived summaries
- Versioned corpora and point-in-time answers
- Handling duplicates and superseded documents
- Data lineage and audit

### Chapter 44: Access Control and Multi-Tenancy

- Permission-aware retrieval: filtering before the model ever sees text
- Mapping source-system ACLs into index metadata; keeping them in sync
- Tenant isolation models for vector data (shared index with filters, namespace per tenant, index per tenant)
- Identity propagation: the user's entitlements vs the agent's technical access
- Noisy-neighbour effects on shared indexes
- Testing for leakage across tenants

### Chapter 45: Observability

- Traces across retrieval and generation steps; spans for each tool call
- Metrics: latency percentiles, token usage, cost per query, retrieval hit rates, empty-result rate
- Logging inputs and outputs safely (PII-aware)
- Quality dashboards fed by online evaluators
- Alerting on symptoms vs causes
- Replaying production queries against new versions

### Chapter 46: Cost and Model Selection

- Token economics: where the money goes in a RAG request
- Small vs large models per stage (rewrite, rerank, generate)
- Model routing by query difficulty
- Context-size discipline: sending fewer, better chunks
- Prompt caching and batch APIs
- Self-hosting vs hosted APIs
- Comparing long-context and RAG costs for your workload

### Chapter 47: Deployment and Operations

- Versioning everything: prompts, chunking configs, embedding models, indexes, evaluators
- CI/CD for RAG: evaluation as a release gate
- Rollout strategies: canary, blue-green, shadow
- Feature flags for retrieval strategies
- Incident response for quality incidents (wrong answers at scale)
- Runbooks and on-call for AI services

### Chapter 48: User Experience and Product Integration

- Chat, search, and hybrid interfaces
- Showing sources, snippets, and confidence
- Feedback capture and correction flows
- Handling follow-ups, clarifying questions, and ambiguous queries
- Enterprise integration with document stores, messaging tools, and ticketing systems
- Setting expectations: what the assistant can and cannot see

---

## PART 7: Security, Privacy, and Safety

### Chapter 49: The RAG Threat Model

- Three layers of risk: data layer, model layer, identity layer
- Retrieval as an authorized path for untrusted content to reach the model
- The embedding layer as part of the trust boundary
- Mapping RAG risks to the OWASP Top 10 for LLM Applications (note: Vector and Embedding Weaknesses is LLM08 in the 2025 list and LLM09 in the 2026 list; verify the current numbering when citing)
- MITRE ATLAS technique for RAG poisoning
- Threat-modelling worksheet for a RAG system

### Chapter 50: Indirect Prompt Injection and Output Handling

- Direct vs indirect prompt injection; payloads hidden in retrieved documents
- How one poisoned document can affect every user whose query retrieves it
- Layered defenses: ingestion screening, instruction/data separation, output validation, least-privilege tools
- Improper output handling downstream (rendering, code execution, tool arguments)
- Excessive agency in agentic RAG
- Testing with red-team documents

### Chapter 51: Poisoning, Leakage, and Embedding-Space Attacks

- Knowledge-base poisoning and sentinel-style detection testing
- Retrieval jamming and other attacks that exploit embedding geometry
- Embedding inversion: recovering text from vectors
- Cross-user and cross-tenant leakage in shared vector stores
- Multimodal embedding poisoning
- Memory and context poisoning in agent memory
- Source validation, integrity audits, and trusted-source allow-lists

### Chapter 52: Privacy, Compliance, and Data Governance

- PII detection and redaction at ingestion and at output
- Data residency and cross-border processing
- Retention, deletion requests, and the "right to be forgotten" across vectors, caches, logs, and backups
- Privacy-preserving retrieval mechanisms
- Audit trails and provenance
- Regulatory considerations by sector `[Unverified]` (confirm specific regulations per jurisdiction when writing)

### Chapter 53: Guardrails and Responsible RAG

- Hallucination mitigation as a system property
- Content safety filters on inputs, retrieved text, and outputs
- Refusal and escalation policies
- Human-in-the-loop for high-stakes domains
- Red teaming and adversarial evaluation
- Documenting limits and known failure modes

---

## PART 8: Applications and Tooling

### Chapter 54: Application Domains

- Enterprise knowledge assistants and document processing
- Customer support and help-desk automation
- Code search and codebase question answering
- Legal and compliance research
- Healthcare and life-science literature
- Finance and market research
- Education and tutoring
- Scientific question answering
- E-commerce and product search
- Time-series and analytics assistants
- For each: typical data, typical failure modes, typical evaluation approach

### Chapter 55: Tooling Landscape and Build vs Buy

- Orchestration frameworks, vector stores, rerankers, embedding providers, parsers, evaluation libraries, observability tools
- Managed RAG services vs assembling components
- Lock-in, portability, and exit costs
- How to evaluate a tool: quick bake-off protocol on your own data
- Keeping a tool inventory current (this landscape changes quickly; verify at reading time)

---

## PART 9: Frontier and Research Landscape

### Chapter 56: Taxonomies and Surveys

- Naive / Advanced / Modular RAG progression
- Pipeline-stage taxonomy: pre-retrieval, retrieval, post-retrieval, generation
- Four-axis taxonomy: efficiency, robustness and security, interactivity, reasoning
- Five retrieval paradigms: sparse lexical, structured data, dense semantic, graph-enhanced, agentic
- Agentic RAG taxonomies and data lifecycle view
- Using surveys to find gaps and avoid reinventing work

### Chapter 57: Emerging Directions

- Reasoning-agentic RAG and reinforcement-learned search
- Multimodal and agentic RAG combined
- Efficiency: cheaper indexing, smaller retrievers, compressed vectors
- Robustness and defense
- Personalization and user-driven retrieval
- Privacy-preserving and on-device RAG `[Unverified]` (confirm current state when writing)
- Better benchmarks and evaluation standards
- Open problems listed in recent surveys

### Chapter 58: Staying Current

- Reading a RAG paper: claims, datasets, baselines, ablations, costs
- Where new work appears (preprint servers, NLP and IR conferences, engineering blogs)
- Reproducing a result on a small scale
- Building a personal evaluation harness that lets you test new ideas in an afternoon

---

## PART 10: Capstone

### Chapter 59: Putting It All Together

- Requirements and success metrics for a real corpus
- Ingestion, chunking, enrichment, and indexing decisions with written trade-offs
- Hybrid retrieval, reranking, and optional graph or multimodal extensions
- Generation with citations and abstention
- Evaluation set, metrics, ablation report
- Security review: access control, injection, poisoning, privacy
- Deployment, observability, cost report, and operations plan
- Final review against decisions made in earlier chapters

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