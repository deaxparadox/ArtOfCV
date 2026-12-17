# 9.3 Prepare queries and passages for their roles

“À quelle heure les commandes ferment-elles en semaine ?” asks when weekday orders close. The matching English handbook passage is a policy statement with a depot and a time. If Alder runs a nearest-vector search, the model must put those two kinds of text close together despite the difference in language, style, and length. That task is called **asymmetric search**. In symmetric search, the two sides have similar roles, as when comparing two support questions for duplication.

A [bi-encoder](QA-4.4-bi-encoders-and-cross-encoders.md) encodes each side independently so Alder can store the passage vectors before any questions arrive. Some models use separate query and document encoders trained to produce compatible vectors. A shared model can also expect distinct prefixes, short strings that appear before the content, or longer task instructions. The multilingual E5 model card specifies the literal English prefixes `query: ` and `passage: ` for retrieval, including with non-English text. The expected convention comes from that model and its training. Apply the convention from the deployed model’s own documentation.

## 9.3 Keep exact citation text while preparing model input

For the Depot A policy, Alder’s reader should see “Weekday orders close at 15:30.” Encoding uses a prepared passage that adds the `passage: ` prefix and the heading `Depot A / Dispatch`. Compare this with [Section 7.5](QA-7.5-chunk-enrichment.md), where retrieval context and source evidence have distinct jobs. The model receives the prepared passage. The citation system still uses the source body and revision. A heading added here carries through token budgeting and caching. A changed heading can require encoding again even when the evidence body is identical.

The Python 3.13 fixture constructs both inputs. An explicit role determines the prefix. It requires text on both paths and permits a heading on the passage path. In a live pipeline the heading comes from parsed document structure. The program checks exact strings, including the untranslated prefix and the space after the colon. It demonstrates formatting and makes no model call. Evaluate the retrieval effect by comparing results from actual model encodings, with both sides prepared according to each candidate’s contract.

Run [`ch9_3_query_vs_document_encoding.py`](code/ch9_3_query_vs_document_encoding.py) from `docs/RAG/code` with `.venv/bin/python -B ch9_3_query_vs_document_encoding.py`.

```python
def prepare_query(question: str) -> str:
    if not question.strip():
        raise ValueError("Question is empty")
    return f"query: {question}"


def prepare_passage(body: str, heading: str = "") -> str:
    if not body.strip():
        raise ValueError("Passage is empty")
    content = f"{heading}\n{body}" if heading else body
    return f"passage: {content}"


if __name__ == "__main__":
    question = "À quelle heure les commandes ferment-elles en semaine ?"
    body = "Weekday orders close at 15:30."
    query = prepare_query(question)
    passage = prepare_passage(body, "Depot A / Dispatch")
    assert query == "query: À quelle heure les commandes ferment-elles en semaine ?"
    assert passage == "passage: Depot A / Dispatch\nWeekday orders close at 15:30."
    assert prepare_passage(body) == "passage: Weekday orders close at 15:30."
    print(query)
    print(passage)
    print("Citation body:", body)
```

```text
query: À quelle heure les commandes ferment-elles en semaine ?
passage: Depot A / Dispatch
Weekday orders close at 15:30.
Citation body: Weekday orders close at 15:30.
```

A client library can supply prompts automatically when calling a method such as `encode_query`. Confirm whether the model configuration or wrapper has already supplied the prefix. A string such as `query: query: …` uses extra tokens and changes the model input. Once the corpus is published, version both preparation functions alongside the index so query workers can prepare text for the same release that produced indexed vectors.

## Try it yourself

Alder adds the document heading to its prepared passages while leaving query formatting alone. Which data must it check before rolling out the change?

**Solution.** Check the full prepared token length, including the new heading and any control tokens. Invalidate cached vectors where the prepared bytes changed, re-embed the affected passages, and test both in-language and cross-language retrieval with the resulting corpus. A heading gains context only if enough of the evidence remains within the input budget.

Preparation yields the exact strings a worker can count, cache, and send. [Section 9.4](QA-9.4-batching-caching-and-rate-limits.md) uses those strings to build a corpus under request and token limits.

## Sources

- [multilingual-e5-base model card](https://huggingface.co/intfloat/multilingual-e5-base), E5 authors. Documents query and passage prefixes, including for non-English inputs.
- [Semantic Search](https://sbert.net/examples/sentence_transformer/applications/semantic-search/README.html), Sentence Transformers. Explains asymmetric search and the query and document encoding methods.

Verified on: 2026-12-17
