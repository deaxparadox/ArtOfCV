# 5.7 How RAG architectures grow as retrieval problems change

Alder’s first handbook assistant retrieves a few passages and sends them to the generator. It works well for ordinary policy lookups. Then it misses paraphrases, confuses current and holiday rules, and receives a question that spans the handbook, the order API, and a carrier bulletin. Those failures happen at different points. Naming the architectural choices helps only if each choice fixes an observed gap.

## Start with the shortest useful path

A **Naive RAG** baseline follows a fixed path: index passages, retrieve a shortlist for the user’s question, and give it to the generator. The small pipeline in [Section 5.3](QA-5.3-core-rag-modules.md) has that shape. Its simplicity makes a trace easy to interpret. It also makes each failure visible before introducing extra behavior. Keep the baseline as a comparison when adding features. Otherwise a new route that helps holiday questions could quietly harm the straightforward cutoff query.

**Advanced RAG** in Gao and colleagues’ survey describes a family of improvements around that pipeline. If employees say “last pickup” while the handbook says “dispatch cutoff,” **pre-retrieval** processing can rewrite the query before search, as in [Section 3.8](QA-3.8-lexical-strengths-and-blind-spots.md). During **retrieval**, choose which indexes or filters to apply, and select candidates using lexical or embedding scores as needed. **Post-retrieval** improvements operate on those candidates, for example with the reranker in [Section 4.4](QA-4.4-bi-encoders-and-cross-encoders.md). Index changes can also make more relevant evidence available: split long pages into coherent passages or attach effective-date metadata. Assess the fix at the stage it changes. Reranking cannot recover the passage omitted by a rewrite or absent from the index.

## Add selectable paths where the input calls for them

**Modular RAG** uses components that can be composed or selected for different requests. A **router** chooses a workflow based on the request or its context. A printer error code can go to an exact-field lookup. An ordinary cutoff question can use the handbook index. A complex order question might combine authorized order data with policy search. The router can be written as ordinary application logic or informed by a model. This flexibility means the team now has to test whether each route works and whether requests reach the right route. An improvement in the fallback search may be invisible if the router sends the affected tickets elsewhere.

**Graph RAG** uses a graph, a representation of entities and the relationships connecting them, somewhere in retrieval or evidence assembly. If Alder needs the carrier exceptions for depots served under one contract, relationships among carrier, depot, and contract can help find evidence across several pages. A graph also has to be built and maintained. Extracting the wrong relationship or leaving an old contract edge in place can systematically bring the wrong evidence into a response. Microsoft’s named **GraphRAG** approach builds an entity graph and summaries of groups of related entities to answer broad corpus questions. That is a specific design. A simpler graph-assisted lookup can use known relationships from a catalog without building those summaries.

**Agentic RAG** lets a model help decide what to retrieve next based on intermediate results. For example, a request about a delay might first reveal the order’s depot, then require a policy lookup for that depot, then a carrier bulletin because an exception is mentioned. The next call depends on what previous calls found. Set explicit tools, permissions, a step and time budget, and a stopping condition. Evaluate whether the flexible path can find enough good evidence without repeating expensive searches. A fixed sequence is still a strong baseline when the data dependencies are known in advance.

```text
fixed baseline: question -> retrieve -> generate

planned routes: question -> route -> selected stages

adaptive path: question -> retrieve -> inspect evidence
                              ^               |
                              +-- more needed-+
```

These labels describe choices teams can combine. The graph changes how the system represents and finds evidence. The agentic loop changes who decides the next action and when. An app can use a graph in a fixed query path, or use an agent to search plain text. Pick the decision that addresses the failure, then evaluate its costs and its effect on the full support workflow.

## Try it yourself

Alder’s weekday and holiday passages both reach the shortlist, but the model sees only the highest result and keeps choosing the wrong day type. A proposal calls for an agent to search again. What smaller change would you test first?

**Solution.** Confirm that the candidate set contains the applicable clause, then test a known day-type filter or a reranker before spending more rounds on search. Compare the rate at which the applicable source reaches generation. An adaptive search loop becomes useful if important evidence depends on facts discovered along the way.

These designs differ in workflow, but they still have to move authoritative evidence from its source into the model request. [Section 5.8](QA-5.8-rag-workflow-phases.md) follows that path across an index update.

## Sources

- [Retrieval-Augmented Generation for Large Language Models: A Survey](https://arxiv.org/abs/2312.10997), Gao et al., 2024 revision. Introduces the Naive, Advanced, and Modular RAG taxonomy.
- [Modular RAG: Transforming RAG Systems into LEGO-like Reconfigurable Frameworks](https://arxiv.org/abs/2407.21059), Gao et al., 2024. Discusses reconfigurable modules, routing, scheduling, and fusion.
- [From Local to Global: A Graph RAG Approach to Query-Focused Summarization](https://arxiv.org/abs/2404.16130), Edge et al., 2025 revision. Describes entity graphs and community summaries for corpus-level questions.
- [Agentic Retrieval-Augmented Generation](https://arxiv.org/abs/2501.09136), Singh et al., April 2026 revision. Surveys model-directed and adaptive retrieval workflows.

Verified on: 2026-12-17
