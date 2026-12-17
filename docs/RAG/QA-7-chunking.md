# Chapter 7. Chunking

Alder’s parser can read the weekday cutoff from the handbook. The next decision is what to index and retrieve together. A chunk that contains the time without its depot or day type can rank well and still fail to support the answer. This chapter builds and evaluates chunking choices against that problem.

Run the examples from `docs/RAG/code` with Python 3.13 and the existing virtual environment. The MiniLM tokenizer comes from [Section 4.2](QA-4.2-from-counts-to-transformers.md), the token-count examples use [Section 1.1’s tiktoken setup](QA-1.1-next-token-prediction.md), and the table example reuses the PDF fixture from [Section 6.3](QA-6.3-document-parsing.md).

- [7.1 Why split documents into chunks?](QA-7.1-why-chunk-documents.md)
- [7.2 Choose a chunking strategy that preserves evidence](QA-7.2-chunking-strategies.md)
- [7.3 How size and overlap change what can be retrieved](QA-7.3-chunk-size-and-overlap.md)
- [7.4 Recover the company, period, and scope a chunk lost](QA-7.4-lost-chunk-context.md)
- [7.5 Add retrieval context while keeping the original evidence](QA-7.5-chunk-enrichment.md)
- [7.6 Chunk tables, code, slides, transcripts, and conversations](QA-7.6-chunking-structured-sources.md)
- [7.7 Measure retrieved evidence and the tokens spent on it](QA-7.7-measuring-chunking-quality.md)
- [7.8 Catch chunking errors before publishing an index](QA-7.8-chunking-mistakes-and-checks.md)

[Back to the roadmap](README.md#chapter-7-chunking)
