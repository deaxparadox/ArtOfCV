# 3.8 Where keyword search excels and where wording gets in the way

Two requests arrive back to back. A printer technician enters “E-4021” and needs the runbook for that specific code. A support engineer asks, “When is the last pickup at Depot A on a weekday?” and means the depot's dispatch cutoff. Alder's keyword retriever handles the code well but ranks the carrier pickup note above the policy for the second request. Both behaviors follow from the same mechanism.

## Preserve the parts that need an exact match

**Lexical search** matches terms in the query with terms in indexed documents. For an identifier, the characters are part of the meaning. `E-4021` and `E-4022` describe different faults despite looking similar. The analyzer from [Section 3.2](QA-3.2-tokenization-and-normalization.md) preserves each code as one term. Searching for `e-4021` points to the two runbook sections carrying that term. A search that expanded by spelling similarity could accidentally suggest the paper-jam procedure.

If the product offers an exact code lookup, use a structured field that represents the runbook's code, then normalize casing consistently for that field. A structured field can distinguish a page whose code actually is `E-4021` from an unrelated page that only mentions it. The demo uses a map from the code value to all applicable section IDs. An unknown exact code yields an empty result. A product can display related suggestions separately if it has a tested rule for doing so. The same idea applies to part numbers, order IDs, and structured policy identifiers.

## Translate local terminology when the scope supports it

A **synonym** is a term treated as equivalent to another for a particular sense. A **paraphrase** expresses a similar idea with different wording, potentially across multiple words. The corpus contains “dispatch cutoff,” while employees sometimes ask for the “last pickup.” These phrases are not interchangeable everywhere. A carrier desk can have an actual last pickup even when a depot stops accepting orders earlier. Given a query about the acceptance deadline, the desired policy can share “Depot A” and “weekday” but have none of the words “last pickup.” The unrelated carrier note can match the rarer word “pickup” and leave the more useful passage below the [top-k](QA-3.7-ranked-retrieval-and-top-k.md) boundary.

Try one narrow **query rewrite**, a change made to the search input to better represent its intended task. In the fixture, the known Depot A weekday phrasing is routed to “depot a weekday dispatch cutoff.” Both searches use the same two eligible sources for the demonstration. The observed ordering change comes from changing the analyzed query, not changing the index or eligibility. Adding alternate terms while keeping the originals is called **query expansion**. It can recover evidence whose wording differs, but extra terms can still score the wrong sense. A rule that always substitutes “cutoff” for “pickup” would misread a question about the carrier's truck schedule.

## Follow both routes in code

Use Python 3.13 and the modules from [Sections 3.1](QA-3.1-retrieval-problem.md), [3.2](QA-3.2-tokenization-and-normalization.md), [3.3](QA-3.3-inverted-index.md), [3.5](QA-3.5-bm25.md), and [3.7](QA-3.7-ranked-retrieval-and-top-k.md). In `exact_code_lookup`, the query is stripped and case-folded, then checked against the field map. The caller supplies a code by itself to this entry point. For the regular search route, `rewrite_dispatch_question` checks for the phrase “last pickup” in the analyzed terms and keeps the known scope of A and weekday. Iterating over pairs from `zip(terms, terms[1:])` checks adjacent terms, so a case that simply contains both words far apart does not trigger this rule. This is a demonstration of a known support phrasing. A production service would need to evaluate ambiguous requests, retain both forms for debugging, or ask a question when the intended meaning is unclear.

Run [`ch3_8_lexical_strengths_and_blind_spots.py`](code/ch3_8_lexical_strengths_and_blind_spots.py) from `docs/RAG/code` with `.venv/bin/python -B ch3_8_lexical_strengths_and_blind_spots.py`.

```python
from ch3_1_retrieval_problem import CORPUS
from ch3_2_tokenization_and_normalization import analyze
from ch3_3_inverted_index import build_index
from ch3_5_bm25 import bm25
from ch3_7_ranked_retrieval_and_top_k import top_k


ERROR_DOCS = {
    "e-4021": ("PRINT-4021", "PRINT-4021-CHECK"),
    "e-4022": ("PRINT-4022",),
}


def exact_code_lookup(code: str) -> tuple[str, ...]:
    return ERROR_DOCS.get(code.strip().casefold(), ())


def rewrite_dispatch_question(query: str) -> str:
    terms = analyze(query)
    last_pickup = ("last", "pickup") in zip(terms, terms[1:])
    if last_pickup and {"depot", "a", "weekday"}.issubset(terms):
        return "depot a weekday dispatch cutoff"
    return query


def main() -> None:
    index, lengths = build_index(CORPUS)
    eligible = {"A-2026", "CARRIER"}
    query = "When is the last pickup at Depot A on a weekday?"
    rewritten = rewrite_dispatch_question(query)
    original_hits = top_k(bm25(index, lengths, query), 1, eligible)
    rewritten_hits = top_k(bm25(index, lengths, rewritten), 1, eligible)

    assert exact_code_lookup(" E-4021 ") == ("PRINT-4021", "PRINT-4021-CHECK")
    assert exact_code_lookup("E-4029") == ()
    assert original_hits[0][0] == "CARRIER"
    assert rewritten_hits[0][0] == "A-2026"
    assert rewrite_dispatch_question("carrier pickup time") == "carrier pickup time"
    print("Exact E-4021:", exact_code_lookup("E-4021"))
    print("Exact E-4029:", exact_code_lookup("E-4029"))
    print("Original top result:", original_hits[0][0])
    print("Scoped rewrite top result:", rewritten_hits[0][0])


if __name__ == "__main__":
    main()
```

```text
Exact E-4021: ('PRINT-4021', 'PRINT-4021-CHECK')
Exact E-4029: ()
Original top result: CARRIER
Scoped rewrite top result: A-2026
```

The code lookup has exact evidence to work with. The natural-language query needed a different route to the same corpus. [Chapter 4](QA-4-embeddings-and-vector-space.md) develops representations that can match some related expressions without an explicit rewrite. Many systems keep a lexical path for exact requests and evaluate which combination of strategies works best on their own traffic.

## Try it yourself

A user asks, “Where does the carrier do its last pickup at Depot A on a weekday?” Would the sample rewrite be safe for this question?

**Solution.** The rule can trigger, because it checks for the phrase and the same depot and weekday cues. The user explicitly asks about the carrier, so rewriting it to a depot cutoff changes the meaning. Keep that query in the carrier scope and add it to the evaluation fixtures so future corrections can be checked against both kinds of request.

[Section 3.9](QA-3.9-search-engines-in-rag.md) moves these matching and filtering choices into a real search engine and traces what the model receives.

## Sources

- [Elasticsearch: Keyword field type](https://www.elastic.co/docs/reference/elasticsearch/mapping-reference/keyword). Describes exact-value and identifier use cases for structured fields.
- [Elasticsearch: Match query](https://www.elastic.co/docs/reference/query-languages/query-dsl/query-dsl-match-query). Documents term analysis and the use of synonym filters for analyzed text.
- [Introduction to Information Retrieval, Section 9.2](https://nlp.stanford.edu/IR-book/pdf/irbookonlinereading.pdf#page=226), Manning, Raghavan, and Schütze, online edition 2009. Describes query expansion and vocabulary-based reformulation.

Verified on: 2026-12-16
