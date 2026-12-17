# 6.4 Clean text and find duplicate passages without erasing revisions

The extractor can now read Alder’s cutoff table. Search still returns several copies of the same policy, each surrounded by the same “Download handbook” menu and “Alder Operations” footer. A cleanup job removes those repetitions. Then it sees that the old 16:00 and new 15:30 policies differ by only one value and wants to collapse them too. A useful cleaner must know why a piece of text is safe to remove.

## Recover the text before changing it

A **character encoding** maps bytes to characters. A connector may know the encoding from an authoritative header, source contract, or file format. If the source is supposed to be UTF-8, decode it as UTF-8 and surface invalid bytes. Replacing every unrecognized byte with a placeholder can hide damage to an identifier or punctuation that governs a rule. Some UTF-8 files start with a **byte order mark**, a marker at the start of the byte stream. Python’s `utf-8-sig` decoder consumes that marker when present. This fixture accepts UTF-8 with or without it. Other known encodings need their own configured decoder.

After decoding, **Unicode normalization** can make canonically equivalent strings comparable. For example, “é” can be written with one character or with an “e” followed by a combining accent. NFC is the normalization form already discussed in [Section 3.2](QA-3.2-tokenization-and-normalization.md). It can bring those sequences to the same form without intentionally deleting the accent. Normalize line endings if the source format permits it. Preserve meaningful blank lines, indentation, units, and punctuation. A source-specific cleaner can operate on parsed blocks rather than flattening a table or code sample into one string.

**Boilerplate** is repeated material such as navigation, cookie notices, and template footers. From the handbook export, drop only the lines already identified as furniture for this template. Removing every repeated heading globally would also erase useful labels such as “Applies only to weekdays.” Keep the original or a versioned source pointer so a parser or cleaner upgrade can be checked against it.

## Distinguish identical content from similar content

A **content hash** is a compact digest derived from bytes. If two cleaned strings have the same SHA-256 digest, it is practical to flag them as exact copies under this cleaning policy. The same text in two places can still belong to different access groups or policy versions. Group it only when the source authority, applicability, and permissions make that grouping safe. Keep the underlying source records and citations so the user can trace the passage back to the appropriate source. Chapter 6’s next section distinguishes that identity from a fingerprint.

For a **near duplicate**, the strings differ but share much of their wording. A **shingle** is a fixed-length run of adjacent tokens. With three-token shingles, “depot weekday cutoff applies” supplies “depot weekday cutoff” and “weekday cutoff applies.” **Jaccard similarity** is the number of shared shingles divided by the number of distinct shingles found in either document. If two sets share three shingles and their union has four, their score is 0.75. In the sample, changing the cutoff affects only shingles that contain changed tokens. Most of the policy can still be shared. Use a high overlap score to suggest inspection, while retaining both versions until effective dates and document identity establish how they relate.

## Run cleanup on two copies and one revision

The Python 3.13 example reuses the analyzer from [Section 3.2](QA-3.2-tokenization-and-normalization.md) for shingling. `clean` decodes strictly, normalizes text, and uses a line’s stripped value only to check for known boilerplate. It returns the original spacing of the retained lines within the simplified text format. `duplicate_key` includes a permission group and version along with the content digest. `shingles` slides an overlapping three-token window and converts each slice to a tuple so it can be stored in a set. `jaccard` returns an undefined result for two empty sets, since there is no useful text to compare. Very short passages with fewer tokens than the window need a separate rule.

Run [`ch6_4_cleaning_and_deduplication.py`](code/ch6_4_cleaning_and_deduplication.py) from `docs/RAG/code` with `.venv/bin/python -B ch6_4_cleaning_and_deduplication.py`.

```python
from hashlib import sha256
from unicodedata import normalize

from ch3_2_tokenization_and_normalization import analyze


BOILERPLATE = {"Alder Operations", "Download handbook", "Internal handbook"}
POLICY = (
    "Depot A weekday dispatch cutoff is 16:00.\n"
    "Use the order intake timestamp in the depot time zone. "
    "Orders received before the cutoff qualify for same day dispatch. "
    "The carrier desk handles pickup and returns after the collection window."
)


def clean(raw: bytes) -> str:
    text = normalize("NFC", raw.decode("utf-8-sig", errors="strict"))
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    kept = [line for line in text.split("\n") if line.strip() not in BOILERPLATE]
    return "\n".join(kept).strip("\n")


def duplicate_key(body: str, access_group: str, policy_version: str) -> tuple[str, str, str]:
    digest = sha256(body.encode("utf-8")).hexdigest()
    return access_group, policy_version, digest


def shingles(text: str, width: int = 3) -> set[tuple[str, ...]]:
    if width <= 0:
        raise ValueError("Shingle width must be positive")
    terms = analyze(text)
    return {tuple(terms[i:i + width]) for i in range(len(terms) - width + 1)}


def jaccard(left: set, right: set) -> float | None:
    union = left | right
    return len(left & right) / len(union) if union else None


def main() -> None:
    original = clean(("Alder Operations\r\n" + POLICY + "\r\nInternal handbook").encode())
    mirror = clean(("Download handbook\n" + POLICY).encode("utf-8-sig"))
    revision = clean(POLICY.replace("16:00", "15:30").encode())
    original_key = duplicate_key(original, "dispatch", "r1")
    same_copy = original_key == duplicate_key(mirror, "dispatch", "r1")
    other_scope = original_key == duplicate_key(mirror, "finance", "r1")
    overlap = jaccard(shingles(original), shingles(revision))

    assert same_copy and not other_scope
    assert duplicate_key(revision, "dispatch", "r2")[-1] != original_key[-1]
    assert overlap is not None and 0.75 < overlap < 1.0
    assert jaccard(shingles(""), shingles("")) is None
    print("Same cleaned text and scope:", same_copy)
    print("Same grouping across different scopes:", other_scope)
    print(f"Old vs revised policy shingle similarity: {overlap:.3f}")

    try:
        clean(b"cutoff: \xff")
    except UnicodeDecodeError:
        print("Invalid UTF-8: detected")
    else:
        raise AssertionError("Bad bytes should surface as a decoding failure")


if __name__ == "__main__":
    main()
```

```text
Same cleaned text and scope: True
Same grouping across different scopes: False
Old vs revised policy shingle similarity: 0.805
Invalid UTF-8: detected
```

The mirror matches the fingerprint after cleanup. The revised cutoff still looks similar, but it has different content and a distinct version. The invalid byte fails decoding so the ingestion pipeline can flag the file or route it to a decoder configured for the actual source format. On large collections, avoid comparing every pair for near duplicates. Start with candidates sharing a source family, metadata, or a scalable similarity index, then apply the comparison to those candidates.

## Try it yourself

Two users can see two mirrored copies of the same text under different permission groups. An engineer proposes keeping just one selectable record and giving it the union of both access lists. What could break?

**Solution.** A reader from one group could see that a restricted source exists, follow a link they should not receive, or inherit document metadata belonging to the other group. It can be possible to reuse stored content internally, provided the system still maintains and enforces separate authorized occurrences and resolves citations through the appropriate source record.

Cleanup can tell Alder that bytes match or that two texts look similar. [Section 6.5](QA-6.5-document-identity-and-versioning.md) explains how to decide which real record and revision a retrieved passage came from.

## Sources

- [Python 3.13: codecs](https://docs.python.org/3.13/library/codecs.html). Documents strict decoding and the UTF-8 signature codec.
- [Unicode Standard Annex #15: Unicode Normalization Forms](https://www.unicode.org/reports/tr15/#Norm_Forms). Defines canonical equivalence and NFC.
- [Introduction to Information Retrieval: Near-duplicates and shingling](https://nlp.stanford.edu/IR-book/html/htmledition/near-duplicates-and-shingling-1.html), Manning, Raghavan, and Schütze, 2008. Describes shingles, Jaccard similarity, and scalable candidate generation.

Verified on: 2026-12-17
