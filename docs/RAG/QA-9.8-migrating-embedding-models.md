# 9.8 Re-embed the corpus and switch query and index together

Alder’s replacement encoder keeps the same output dimension as its predecessor. The application swaps the query model while the old index is still serving. Requests succeed, but “weekday cutoff” starts returning the printer guide. A length check can tell that two arrays fit the same field. It cannot tell whether a coordinate describes the same learned feature in both models.

An **embedding space** is the set of vector representations a particular encoding pipeline produces and compares. A different checkpoint can change distances and ordering even when it produces the same number of coordinates. Changes to pooling, normalization, tokenization, or intended query and document instructions can also affect comparisons. Record the whole release contract, including query and document preparation, model revision, output dimension, normalization and similarity metric. Keep the index schema tied to it. If a provider explicitly supplies compatible spaces or a tested conversion, follow that contract. A routine upgrade between independently trained models should build new document vectors and use its paired query path.

## 9.8 See a perfectly valid score answer the wrong question

In this controlled fixture, the old encoder uses the first coordinate for policy and the second for printers. The new encoder swaps them. Both have two dimensions. In the old space, a policy query `(1, 0)` gives the policy passage score 1 and the printer passage score 0. The new query `(0, 1)` against the old index gives exactly the opposite scores. Re-embedding the corpus under the new convention swaps the two document vectors too, restoring the match. These are made-up vectors that isolate the compatibility failure. Real models can alter geometry in more complicated ways than swapping axes.

In the Python 3.13 example, a `Release` bundles an encoder revision with a tuple of vectors, standing in for fixed query and index targets. `best_match` checks the supplied query revision against the index binding before scoring. The script first passes through a deliberately unchecked calculation to expose the problem. Then it pins an old request’s release and changes `active` to the new pair. The earlier request still queries its old pair, while a subsequently started request uses the new pair. A forced mix of releases fails even though the dimensions match.

Run [`ch9_8_migrating_embedding_models.py`](code/ch9_8_migrating_embedding_models.py) from `docs/RAG/code` with `.venv/bin/python -B ch9_8_migrating_embedding_models.py`.

```python
from dataclasses import dataclass

Vector = tuple[float, ...]


@dataclass(frozen=True)
class Release:
    revision: str
    vectors: tuple[tuple[str, Vector], ...]


def best_match(query: Vector, query_revision: str, index: Release) -> str:
    if query_revision != index.revision:
        raise ValueError("Query and index revisions differ")

    def score(row: tuple[str, Vector]) -> float:
        return sum(left * right for left, right in zip(query, row[1], strict=True))

    return max(index.vectors, key=score)[0]


if __name__ == "__main__":
    old = Release("encoder-a", (("policy", (1, 0)), ("printer", (0, 1))))
    new = Release("encoder-b", (("policy", (0, 1)), ("printer", (1, 0))))
    query_a, query_b = (1, 0), (0, 1)

    # Show what a raw index would return without a compatibility check.
    mixed_scores = {name: vector[1] for name, vector in old.vectors}
    wrong = max(mixed_scores, key=mixed_scores.__getitem__)
    assert wrong == "printer"
    print("New query on old vectors without a guard:", wrong)

    active = old
    in_flight = active
    active = new
    pinned_result = best_match(query_a, in_flight.revision, in_flight)
    new_result = best_match(query_b, active.revision, active)
    assert pinned_result == new_result == "policy"
    print("Pinned old request:", pinned_result)
    print("New request:", new_result)

    try:
        best_match(query_b, new.revision, old)
    except ValueError as error:
        print("Mixed request rejected:", error)
    else:
        raise AssertionError("Mixed embedding revisions were accepted.")
```

```text
New query on old vectors without a guard: printer
Pinned old request: policy
New request: policy
Mixed request rejected: Query and index revisions differ
```

## 9.8 Build alongside the live release and catch up

Take a versioned source snapshot and record an event high-water mark, the newest ingestion event the snapshot includes. Build the new index from that snapshot, using the new preparation and encoder rather than recoding old vectors. Keep processing changes after the mark. Stream changes into both releases or replay a durable log into the new one. Reconcile upserts, deletions, and permission changes before enabling live requests. This is where [Section 8.5’s tombstones](QA-8.5-updates-and-deletes.md) matter: a replay or rollback cannot put withdrawn evidence back in view. The in-memory example models a release binding only. A running service also needs current access and deletion enforcement, including against older releases whose requests are still in flight.

Check expected counts and evidence coverage, and verify freshness with the database’s visibility rules. Run fixed queries with the old and new pairs. A **shadow** run compares output from the new pair without returning it to the user. A **canary** exposes a small approved share of live requests to the new release while the team monitors it. Keep request latency, evidence hit rates, and failure counts by release, and check for specific regressions from [Section 9.5](QA-9.5-evaluating-embedding-candidates.md). Cache namespaces and index targets should include the release so stale results from one space cannot slip into another.

Switch a single release record that identifies both the query encoder and the index. Read it once per request. An index alias can redirect searches in its own store, while the application still controls which encoder handles the query. Keep the old paired targets available for rollback only as long as you can honour current deletion and permission decisions. After old traffic drains and the rollback window closes, retire the old build and its derived caches according to their lifecycles.

## Try it yourself

Alder has finished re-embedding its snapshot. Ten minutes later it switches the query path and index together, but a deleted holiday passage returns. The spaces match. Where did the migration fail?

**Solution.** The snapshot contained the holiday passage and the new release was published without reflecting a later delete or enforcing it in the serving gate. Catch up from the captured high-water mark, verify freshness, and carry deletion state across all releases before opening the new path.

An encoder and its indexed corpus form a pair. Preserving that pairing makes model upgrades observable, reversible, and explainable. [Chapter 10](README.md#chapter-10-vector-stores-and-approximate-nearest-neighbour-search) takes up how the index finds neighbours once it contains the right vectors.

## Sources

- [Semantic Search](https://sbert.net/examples/sentence_transformer/applications/semantic-search/README.html), Sentence Transformers. Explains embedding queries and documents into the same vector space.
- [Aliases](https://www.elastic.co/docs/manage-data/data-store/aliases), Elastic. Documents how index aliases can support switching to a rebuilt index.
- [Check data freshness](https://docs.pinecone.io/guides/data/check-data-freshness), Pinecone. Documents the visibility gap between acknowledged writes and subsequent searches.

Verified on: 2026-12-17
