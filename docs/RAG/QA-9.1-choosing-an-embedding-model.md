# 9.1 Choose an embedding model against the work it must do

Alder’s support desk wants “How late can I order for it to leave today?” to find the Depot A weekday policy. It also needs “E-4021” to find the right printer procedure and a French question to find the authorized English handbook. The same model may handle the first question well, confuse similar error codes, and miss the cross-language match. Before choosing an encoder, describe what an acceptable result looks like for each case.

An **embedding model** maps input text to a vector, an ordered list of numbers. Search compares a query vector with document vectors using a similarity function, as in [Section 4.3](QA-4.3-similarity-measures.md). Three properties show up immediately in Alder’s work. Quality is whether the right evidence gets into the result budget. A model’s input limit determines how much prepared text it can read. Its output dimension is how many numbers it stores per input. The last two properties are independent. More coordinates give the index more values to store and compare, but the practical test of quality is the evidence it retrieves.

## 9.1 Price the shape of the workload

The existing all-MiniLM-L6-v2 example uses 384 coordinates and a 256-token input limit in [Section 4.2](QA-4.2-from-counts-to-transformers.md). A prepared passage includes headings, instructions if required, and any tokenizer-added control tokens. Count the whole prepared input with that model’s tokenizer. When a chunk exceeds the limit, truncation can remove the very qualification Alder needs, as [Section 7.1](QA-7.1-why-chunk-documents.md) demonstrates. Record how often passages near the limit occur and which sections lose content.

Suppose Alder stores one million vectors as 32-bit floating-point values, at four bytes per value. At 384 dimensions, the raw vectors occupy 1.536 GB using decimal gigabytes. A 768-dimensional alternative takes 3.072 GB under the same assumptions. Add the store’s indexing structures, metadata, and extra copies separately. During a migration, the old and new copies may both occupy storage. Those figures are arithmetic estimates for raw vectors. They provide neither the complete memory bill nor a speed forecast.

Measure latency from the point where the application starts preparing the query until it receives the vector. Include waiting for local compute or the hosted network round trip. A p95 latency of 120 milliseconds means that 95 percent of the measured requests finished in 120 milliseconds or less, subject to the measurement’s percentile method. Compare runs at representative concurrency and query lengths. Ingestion has its own throughput target, measured in processed chunks or tokens per unit time. A batch setting that helps rebuild a million passages can make an interactive request wait too long to fill its batch.

## 9.1 Turn constraints into selection criteria

Check language coverage on the combinations Alder serves. French queries against French passages and French queries against English passages are different tests. Keep exact identifier retrieval in the evaluation too. An embedding candidate can ship alongside a lexical path that searches literal terms, as in [Section 8.6](QA-8.6-namespaces-collections-and-multi-index-layouts.md). A multilingual model card can identify plausible candidates, while [Section 9.5](QA-9.5-evaluating-embedding-candidates.md) shows how to test them on local evidence.

Check the licence for the exact weights and any redistribution or deployment conditions that apply to Alder’s use. The availability of a downloadable checkpoint tells you where to get the weights. Its licence and related terms tell you what you can do with them. For a hosted option, include the initial corpus build, recurring updates, and online queries in token-based billing estimates. For a self-hosted option, account for hardware utilisation, capacity under bursts, and operations. Both options still need storage and a way to rebuild.

## Try it yourself

A 768-dimensional model improves French retrieval, but once an hour the ingestion worker delays interactive requests. What could Alder change before looking for a different model?

**Solution.** Test separate capacity or scheduling for query encoding and ingestion. The French gain concerns the model’s retrieval behaviour. The hourly delay can come from two kinds of work competing for one queue or processor. Re-measure online p95 at the same query load and check that ingestion still meets its completion target.

Those measurements depend on where the encoder runs. [Section 9.2](QA-9.2-hosted-vs-self-hosted.md) follows a query and a corpus build across that deployment boundary.

## Sources

- [all-MiniLM-L6-v2 model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), Sentence Transformers. Describes intended uses, vector dimension, and default truncation.
- [Vector embeddings](https://developers.openai.com/api/docs/guides/embeddings), OpenAI. Documents embedding models, output dimension settings, and token-based pricing units.
- [Multilingual E5 Text Embeddings: A Technical Report](https://arxiv.org/abs/2402.05672), Wang and colleagues, 2024. Describes multilingual model variants and evaluations.

Verified on: 2026-12-17
