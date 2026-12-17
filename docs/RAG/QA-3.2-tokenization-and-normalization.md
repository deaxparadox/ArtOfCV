# 3.2 Tokenization, normalization, and vocabulary choices

The literal scan misses “weekday CUTOFF” when the handbook inserts words between the two terms. It also has trouble distinguishing what should be flexible from what should stay exact. The dispatch topic should match across capitalization. In the printer runbook, `E-4021` must stay distinct from `E-4022`. The team needs rules for turning text into the terms it will search.

## Decide what can be compared

A **tokenizer** splits text into individual pieces, called tokens. In a search engine, a token can represent a word, an identifier, or another meaningful span. A **term** is a value the index uses for matching, often derived from a token. The tokenizer from [Section 1.1](QA-1.1-next-token-prediction.md) served a language model and made token IDs for model computation. Here Alder chooses terms for matching and inspecting search results. The two components can use different boundaries.

Splitting on spaces alone turns “E-4021: label printer offline.” into pieces that retain the colon and period. Splitting on every punctuation mark loses the association between the `E` and `4021`. The example first recognizes Alder's ASCII error-code format, then falls back to runs of letters and digits. The output includes `e-4021` as one term and `offline` without its trailing period. A **phrase match** can later require that several terms occur in order and next to one another. Tokenization gives a phrase matcher its units, while [Section 3.3](QA-3.3-inverted-index.md) discusses what the index must store to enforce adjacency.

**Normalization** maps forms the system wants to treat as equivalent to a shared representation. The demo uses `casefold()` for case-insensitive comparisons and **NFC**, a Unicode normalization form that composes canonically equivalent character sequences where possible. For example, a precomposed “é” and an “e” followed by a combining accent can yield the same term. Case folding and NFC do not remove the accent. Apply compatible analysis to documents and queries. If one splits error codes and the other preserves them, the index can contain the right source and still fail to match.

## Choose what to drop or collapse

**Stop words** are terms a search configuration chooses to ignore, often because they occur frequently and add little to many queries. Removing “the” may help a keyword-only lookup, though doing so can change a phrase search. Removing “a” would be costly here because `A` identifies a depot. Removing “not” can drop the distinction between an instruction and a prohibition. For Alder's sample analyzer, stop-word removal is optional and deliberately limited to `the`, `is`, and `at`. Leaving it off for indexing preserves those terms for later experiments. Frequent terms can also be downweighted at ranking time, as in [Section 3.4](QA-3.4-boolean-and-tf-idf.md).

**Stemming** uses heuristics such as suffix rules to group word forms into a shared stem, which may not be a dictionary word. A stemmer can group “dispatching” and “dispatches” without understanding their grammar. **Lemmatization** aims to find the dictionary base form, or **lemma**, using lexical or grammatical information. A lemmatizer that recognizes “went” as a verb can map it to “go” even though stripping suffixes would miss that relationship. Both approaches can broaden term matching. They also change which terms coincide, so evaluate them on actual queries and keep identifiers in a field that preserves the distinction the operation requires. The runnable analyzer deliberately leaves morphology unchanged so we can trace every term in the following lessons.

## Build and inspect the analyzer

Python 3.13's `re.compile` builds a reusable regular expression, a pattern for recognizing strings. The first alternative uses word boundaries `\b` around the code shape `[a-z]+-[0-9]+`. The second uses `[^\W_]+`: exclude non-word characters and underscores, which leaves runs of Unicode alphanumeric characters for this pattern. `findall` returns the recognized pieces in order. When stop-word removal is enabled, the list comprehension retains only terms absent from the configured set. Run the same analysis on document text and query text.

Run [`ch3_2_tokenization_and_normalization.py`](code/ch3_2_tokenization_and_normalization.py) from `docs/RAG/code` with `.venv/bin/python -B ch3_2_tokenization_and_normalization.py`.

```python
import re
import unicodedata


TOKEN = re.compile(r"\b[a-z]+-[0-9]+\b|[^\W_]+")
STOP_WORDS = {"the", "is", "at"}


def analyze(text: str, *, drop_stop_words: bool = False) -> list[str]:
    normalized = unicodedata.normalize("NFC", text.casefold())
    terms = TOKEN.findall(normalized)
    if drop_stop_words:
        return [term for term in terms if term not in STOP_WORDS]
    return terms


def main() -> None:
    error = analyze("E-4021: Label printer offline.")
    policy = analyze("The Depot A cutoff is at 16:00.", drop_stop_words=True)
    accent = analyze("CAFE\u0301")
    assert error == ["e-4021", "label", "printer", "offline"]
    assert policy == ["depot", "a", "cutoff", "16", "00"]
    assert accent == analyze("Café") == ["café"]
    assert analyze("E\u20114021") == ["e", "4021"]
    assert analyze("dispatching dispatches") == ["dispatching", "dispatches"]
    print("Error terms:", error)
    print("Policy terms after stop words:", policy)
    print("Composed term:", accent)


if __name__ == "__main__":
    main()
```

```text
Error terms: ['e-4021', 'label', 'printer', 'offline']
Policy terms after stop words: ['depot', 'a', 'cutoff', '16', '00']
Composed term: ['café']
```

The code keeps the positions implicit in the ordering of the returned list. It is a small analyzer for this corpus. Languages that require more sophisticated word segmentation or identifiers using a different alphabet or dash need rules designed for their data.

## Try it yourself

A ticket uses the visually similar non-breaking hyphen in “E‑4021”. How will the analyzer differ from its output for an ASCII hyphen, and where could Alder correct the difference?

**Solution.** This tokenizer produces `e` and `4021` for the non-breaking version. Its code rule only recognizes the ASCII hyphen, and NFC leaves that distinction. If the catalog treats these spellings as equivalent, normalize that hyphen in the identifier recognizer on both ingestion and search. Cover collisions with tests before applying the change to all text.

Now that the handbook and query use comparable terms, [Section 3.3](QA-3.3-inverted-index.md) stores their locations by term so most requests do less work.

## Sources

- [Introduction to Information Retrieval, Chapter 2](https://nlp.stanford.edu/IR-book/pdf/irbookonlinereading.pdf#page=59), Manning, Raghavan, and Schütze, online edition 2009. Explains tokenization, equivalence classes, stop words, stemming, and lemmatization.
- [Unicode Standard Annex #15: Unicode Normalization Forms](https://www.unicode.org/reports/tr15/#Norm_Forms). Defines canonical equivalence and NFC.
- [Python 3.13: Regular expression operations](https://docs.python.org/3.13/library/re.html#regular-expression-syntax). Documents alternation, boundaries, and Unicode word-character matching.

Verified on: 2026-12-16
