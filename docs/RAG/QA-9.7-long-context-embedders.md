# 9.7 Use long context without losing the passage

The holiday table says “For the winter closure, use the exception above.” In Alder’s handbook, “above” refers to a Depot A heading and an earlier 13:00 cutoff. If a chunk starts at the reference, an encoder that sees only that chunk has no opportunity to connect the two. Adding the heading as in [Section 7.4](QA-7.4-lost-chunk-context.md) can help. A model with room to read more raises another possibility. Give the encoder more context while keeping the answer evidence easy to retrieve and cite.

There are three sizes to manage. The **encoder input window** controls how much text the embedding model sees together. The **retrieval unit** is what a search hit identifies. The **answer context budget** limits the text sent to the generator. A long-context model increases the first size. The other two remain choices Alder can test. For example, BGE-M3 documents an input sequence length of up to 8,192 tokens, compared with the 256-token setting in the earlier MiniLM demonstration. Each model uses its own tokenizer and count. A longer supported window establishes what fits, while retrieval tests establish what gets found.

## 9.7 Decide where to combine token representations

If Alder embeds one large section to one vector, the 13:00 restriction and several unrelated details all contribute to one representation. The whole section may score well for broad questions. A specific exception can also become hard to distinguish from vaguely similar text. And if the generator receives the entire section, it may use most of the evidence budget on one hit. Smaller independently encoded chunks keep the evidence unit tight, but reproduce the problem of a reference stranded without its context.

**Late chunking** first runs a long sequence through a compatible model to produce contextual token vectors. It then pools tokens within each chunk’s boundaries. **Pooling** combines several token vectors into one chunk vector, often by averaging in this method. In ordinary early chunking, the passage containing “exception above” is separated before the encoder runs. In late chunking its token representations can include information from the heading and the earlier cutoff. The pooled vector still corresponds to the smaller passage.

```text
early: split text -> encode each part -> pool each part
late:  encode full text -> split token vectors -> pool
```

Suppose the heading and actual cutoff occupy tokens 1–40 and the reference occupies tokens 65–82. With late chunking, the model processes both spans in the same input. The vector for the reference can be pooled from tokens 65–82, even though those token representations were computed in context. A citation to tokens 65–82 still points only to the reference text. If the answer requires the numeric 13:00 evidence, retrieve the cutoff passage too or expand through the authorized parent, then verify that the displayed evidence supports the answer. A vector’s neighbours cannot substitute for source text.

## 9.7 Choose safe and useful boundaries for the encoder

The method needs access to token-level outputs and a supported pooling pipeline. An endpoint that returns only one pooled vector per submitted input gives the application no token vectors to split afterward. If a document exceeds the actual model window, start from appropriately scoped sections or overlapping windows and make their mapping to source spans explicit. Preserve a consistent mapping between tokenizer offsets and the text returned to readers.

Keep each encoding window within an authorized context. If a supervisor note contributes to the representation of a generally accessible passage, the indexed vector is derived partly from restricted text even when the displayed snippet omits it. Partition the source before combining those contexts according to the permissions model of [Section 8.1](QA-8.1-what-to-store-with-each-chunk.md). Evaluate early chunking with scoped enrichment, larger retrieval units, and late chunking on the same evidence spans. Include changes to ingestion time, memory, retrieval recall, and how much usable evidence fits into the generator’s budget. A change early in one long encoding window can require re-encoding all chunk vectors drawn from that window.

## Try it yourself

A long-context encoder finds the “exception above” passage first, but the answer consistently omits the 13:00 time. Which boundary would you inspect?

**Solution.** Check the retrieval unit and answer context first. The result may identify the right part of the document while supplying only the cross-reference. Follow the authorized link to the source passage or retrieve its neighbour, then allocate enough generator context to carry the numeric evidence. Increasing the encoder window alone does not add text to the prompt.

Changing the encoder or how it pools passages changes what the index stores. [Section 9.8](QA-9.8-migrating-embedding-models.md) follows that change through a rollout with live searches.

## Sources

- [Late Chunking: Contextual Chunk Embeddings Using Long-Context Embedding Models](https://arxiv.org/abs/2409.04701), Günther and colleagues, revision 3, 2025. Describes encoding before splitting and pooling the token vectors.
- [BGE-M3 model card](https://huggingface.co/BAAI/bge-m3), BAAI. Documents the model’s maximum input sequence length.
- [all-MiniLM-L6-v2 model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), Sentence Transformers. Documents default truncation at 256 word pieces.

Verified on: 2026-12-17
