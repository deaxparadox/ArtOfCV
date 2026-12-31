# Chapter 20. Structured Data, Tables, and Multi-Source Retrieval

So far every answer lived in a passage of text. Alder's support desk now gets questions that no passage answers: which orders were late, what it costs to send 8 kg to the Islands, whether one particular customer is owed money. The answers sit in a database, in a table inside a tariff document, in a carrier's tracking service and in the handbook, sometimes in two of them at once.

This chapter treats each of those as something a retriever can read, then deals with choosing among them, merging what comes back, and keeping a model that writes queries from doing damage.

The examples run from `docs/RAG/code` with `.venv/bin/python -B`, under Python 3.13. They share [`ch20_alder.py`](code/ch20_alder.py), which holds a fictional orders database, a rate card and four policies. The database is SQLite, which ships with Python.

- [20.1 Retrieval over relational data: text-to-SQL](QA-20.1-text-to-sql-as-a-retriever.md)
- [20.2 Tables inside documents](QA-20.2-tables-inside-documents.md)
- [20.3 Knowledge bases, APIs and search engines](QA-20.3-heterogeneous-sources.md)
- [20.4 Source routing and federated retrieval](QA-20.4-source-routing-and-federated-retrieval.md)
- [20.5 Combining structured and unstructured evidence](QA-20.5-combining-structured-and-unstructured-evidence.md)
- [20.6 Guardrails for generated queries](QA-20.6-guardrails-for-generated-queries.md)

[Back to the roadmap](README.md#chapter-20-structured-data-tables-and-multi-source-retrieval)
