# 9.4 Batch and cache embeddings within service limits

Alder’s overnight import contains 20,000 prepared passages, many unchanged since yesterday. Sending one request per passage wastes the provider’s request allowance. Sending everything in one call can violate input limits or create a huge unit of retry work. A **batch** is a group of inputs encoded together. Alder needs batches small enough to fit and a way to avoid sending text already encoded for the same purpose.

## 9.4 Count work before queuing it

Check three limits separately: tokens in one input, items and total input tokens in one request, and throughput over a time window. A 40-token live question can be affordable by itself and still get throttled because ingestion has already spent the minute’s allowance. Group prepared inputs by a token budget and an item limit. For a local model that pads sequences to equal length in a batch, grouping similar lengths also reduces the amount of padding. Use the actual configured tokenizer and count the prepared text from [Section 9.3](QA-9.3-query-vs-document-encoding.md).

Put tenant scope, model revision, preparation role and version, and the exact prepared text or its digest in the cache identity. Include settings that change output or preprocessing, such as requested dimensions, if they are not already part of the release identifier. On replay, retrieve the vector from the cache and still publish it under each chunk’s own identity. Identical prepared text can reuse computation within the allowed scope. A document’s provenance, permission record, and deletion lifecycle remain attached to its individual chunk. Coordinate retention for the cache as well as the index.

## 9.4 Walk through a retry and a later replay

The fixture uses precomputed illustrative token lengths, a maximum of two inputs and six tokens per batch, and a request stub. Input lengths are 3, 3, and 4, with a duplicate of the first input. A dictionary named `pending` retains the first occurrence of each uncached key. The first pair exactly fills the token budget. Adding the four-token passage would cross it, so that passage starts a new batch. The stub throttles the first call only. The worker retries the same batch and stores entries only after checking that all outputs arrived.

HTTP 429 means the server is limiting the rate of requests. A production scheduler should distinguish temporary throttling from exhausted account quota. For temporary limits, respect a retry delay such as the `Retry-After` header when the service supplies it. Otherwise use bounded exponential backoff, which increases the time between attempts, with random variation called **jitter** to spread out retries. Limit parallel in-flight work and budget both tokens and requests. Retried requests may still consume quota. The example logs one retry immediately so it can test the state transition without sleeping or making real calls.

Run [`ch9_4_batching_caching_and_rate_limits.py`](code/ch9_4_batching_caching_and_rate_limits.py) from `docs/RAG/code` with `.venv/bin/python -B ch9_4_batching_caching_and_rate_limits.py`.

```python
from collections.abc import Iterator

Item = tuple[str, int]
Key = tuple[str, str, str, str]


class Throttled(Exception):
    pass


def batches(items: list[Item]) -> Iterator[list[Item]]:
    batch = []
    tokens = 0
    for item in items:
        text, length = item
        if not 1 <= length <= 6:
            raise ValueError(f"Input outside token budget: {text!r}")
        if len(batch) == 2 or tokens + length > 6:
            yield batch
            batch, tokens = [], 0
        batch.append(item)
        tokens += length
    if batch:
        yield batch


def embed_missing(
    items: list[Item], cache: dict[Key, int], service
) -> list[int]:
    keys = [
        ("alder", "fixture-r1", "passage-v1", text) for text, _ in items
    ]
    pending = {}
    for key, item in zip(keys, items, strict=True):
        if key not in cache:
            pending.setdefault(key, item)

    for batch in batches(list(pending.values())):
        texts = [text for text, _ in batch]
        try:
            outputs = service(texts)
        except Throttled:
            print("Throttled; retrying this batch once.")
            outputs = service(texts)
        if len(outputs) != len(texts):
            raise ValueError("Incomplete batch response")
        for text, output in zip(texts, outputs, strict=True):
            cache["alder", "fixture-r1", "passage-v1", text] = output

    return [cache[key] for key in keys]


class FakeService:
    calls = 0

    def __call__(self, texts: list[str]) -> list[int]:
        self.calls += 1
        print(f"Request {self.calls}: {texts}")
        if self.calls == 1:
            raise Throttled
        return [len(text) for text in texts]


if __name__ == "__main__":
    rows = [("Weekday cutoff", 3), ("Holiday cutoff", 3),
            ("Printer reset procedure", 4), ("Weekday cutoff", 3)]
    service = FakeService()
    cache: dict[Key, int] = {}
    first = embed_missing(rows, cache, service)
    replay = embed_missing(rows, cache, service)
    assert first == replay == [14, 14, 23, 14]
    assert service.calls == 3 and len(cache) == 3
    print("Output in original order:", replay)
    print("Total requests after replay:", service.calls)
```

```text
Request 1: ['Weekday cutoff', 'Holiday cutoff']
Throttled; retrying this batch once.
Request 2: ['Weekday cutoff', 'Holiday cutoff']
Request 3: ['Printer reset procedure']
Output in original order: [14, 14, 23, 14]
Total requests after replay: 3
```

The stub returns character counts as stand-ins for embeddings and keeps them in input order. If the real response identifies outputs with an index field, validate and reorder by that field before merging. The cache is a Python dictionary here. An interrupted process loses it. A durable build needs a persistent cache or checkpoint, idempotent writes from [Section 8.5](QA-8.5-updates-and-deletes.md), and a clear policy for which errors get retried.

## Try it yourself

Alder changes the E5 passage preparation to include depot names. The display body and raw content hash stay the same. What happens if the cache uses only that raw hash?

**Solution.** The worker sees a hit and reuses the vector for the old input. The cache key must identify the prepared input and the encoder contract so changed retrieval text gets encoded. Track chunk lineage separately so the display body still refers to its original source.

A faster build helps Alder test more choices. [Section 9.5](QA-9.5-evaluating-embedding-candidates.md) sets up a test where a faster or more popular encoder still has to find the evidence.

## Sources

- [Create embeddings](https://developers.openai.com/api/reference/resources/embeddings/methods/create), OpenAI. Documents per-input and aggregate request limits and the response index.
- [Rate limits](https://developers.openai.com/api/docs/guides/rate-limits), OpenAI. Explains request and token throughput controls, backoff, jitter, and retry accounting.

Verified on: 2026-12-17
