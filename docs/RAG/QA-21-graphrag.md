# Chapter 21. GraphRAG

Alder's operations team writes short notes all day: who shipped an order, which depot a carrier works from, what equipment a depot uses, who supplies its firmware. Each note is clear on its own. The interesting questions need several of them at once, or all of them.

**GraphRAG** is retrieval-augmented generation that first records how facts connect, as a graph of things and the links between them, and then retrieves along those links. This chapter builds one on twenty notes, measures what it adds over the flat retrieval of earlier chapters, and counts what it costs.

The examples run from `docs/RAG/code` with `.venv/bin/python -B`, under Python 3.13. They share [`ch21_alder.py`](code/ch21_alder.py), a fictional set of notes. The graph code is plain Python, with no graph library, so each algorithm is visible.

- [21.1 Why flat chunk retrieval struggles](QA-21.1-why-flat-retrieval-struggles.md)
- [21.2 The three-stage workflow](QA-21.2-the-three-stage-workflow.md)
- [21.3 Building graphs from text](QA-21.3-building-graphs-from-text.md)
- [21.4 Graph structures](QA-21.4-graph-structures.md)
- [21.5 Community detection and community summaries](QA-21.5-community-detection-and-summaries.md)
- [21.6 Retrieval over graphs](QA-21.6-retrieval-over-graphs.md)
- [21.7 Graph evidence in prompts](QA-21.7-graph-evidence-in-prompts.md)
- [21.8 Graph databases and query languages](QA-21.8-graph-databases-and-query-languages.md)
- [21.9 Domain-specific GraphRAG](QA-21.9-domain-specific-graphrag.md)
- [21.10 Costs](QA-21.10-costs.md)
- [21.11 Benchmarks and when GraphRAG is overkill](QA-21.11-benchmarks-and-overkill.md)

[Back to the roadmap](README.md#chapter-21-graphrag)
