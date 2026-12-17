# Chapter 6. Data sources and ingestion

Alder’s handbook says the new weekday cutoff is 15:30. For search to deliver that fact, ingestion has to acquire the right revision, preserve its scope and table structure, and publish it with enough metadata for the next stage to use it. This chapter follows that path and shows how to find a defect before changing the retriever.

The examples run from `docs/RAG/code` under Python 3.13 in the existing virtual environment. The PDF examples use the PyMuPDF setup in [Section 6.3](QA-6.3-document-parsing.md). The source files and change feed are fictional fixtures. The SQLite transactions and PDF parsing run locally.

- [6.1 Which sources can answer the question?](QA-6.1-data-sources.md)
- [6.2 Connectors, crawlers, and incremental synchronization](QA-6.2-connectors-and-sync.md)
- [6.3 Parse PDFs without losing headings, cells, and reading order](QA-6.3-document-parsing.md)
- [6.4 Clean text and find duplicate passages without erasing revisions](QA-6.4-cleaning-and-deduplication.md)
- [6.5 Keep identity, versions, URLs, and timestamps separate](QA-6.5-document-identity-and-versioning.md)
- [6.6 Quality gates, quarantine, and ingestion logs](QA-6.6-ingestion-quality-gates.md)
- [6.7 Why errors in the corpus survive good retrieval](QA-6.7-debugging-ingestion-failures.md)

[Back to the roadmap](README.md#chapter-6-data-sources-and-ingestion)
