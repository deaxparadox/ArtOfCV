# Chapter 14. Query Transformation and Routing

Alder's assistant reaches real dispatchers, and they do not write like a handbook. "my label thing is showing E4022" returns the procedure for the wrong error. "and on holidays?" returns the wrong depot. This chapter works on the step between what a person types and what the retriever is asked: rewording it, splitting it, filtering it, sending it to the right place, and deciding when none of that is worth the wait.

Run the examples from `docs/RAG/code` with Python 3.13 and `.venv/bin/python -B`. The sections share one twelve-chunk corpus in [`ch14_alder.py`](code/ch14_alder.py) and the MiniLM setup from [Section 4.2](QA-4.2-from-counts-to-transformers.md). Section 14.2 also uses the Flan-T5 files from [Section 13.2](QA-13.2-wiring-the-rag-pipeline.md). Where a section needs the output of a capable language model, that output is written by hand and labelled as scripted, so the examples repeat exactly and need no API key. Retrieval results are real measurements on this small corpus. They illustrate mechanisms and are not benchmarks.

- [14.1 Why the question a person types is a poor search query](QA-14.1-why-user-queries-are-bad-search-queries.md)
- [14.2 Rewrite a follow-up so it can stand on its own](QA-14.2-query-rewriting-and-condensation.md)
- [14.3 Ask the question several ways and merge the results](QA-14.3-query-expansion-and-result-fusion.md)
- [14.4 Search with a made-up answer](QA-14.4-hypothetical-document-embeddings.md)
- [14.5 Step back from the details to find the rule](QA-14.5-step-back-prompting.md)
- [14.6 Break a question into the lookups it actually needs](QA-14.6-query-decomposition.md)
- [14.7 Turn words into filters](QA-14.7-self-querying.md)
- [14.8 Decide where a question should go](QA-14.8-routing.md)
- [14.9 Query-complexity classifiers and lightweight routers](QA-14.9-query-complexity-classifiers.md)
- [14.10 What query transformation costs](QA-14.10-cost-and-latency-of-query-side-calls.md)

[Back to the roadmap](README.md#chapter-14-query-transformation-and-routing)
