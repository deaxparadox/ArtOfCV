# 6.6 Quality gates, quarantine, and ingestion logs

Overnight, Alder fetches four handbook records. One has a complete policy table. One is a scanned page from which the parser extracted nothing. One has no usable access mapping. The last is a format this connector does not support. If ingestion merely counts successful downloads, the job looks healthy. Search needs a stronger guarantee: every published record reached a known quality and authorization state.

## Make the publishing decision explicit

A **quality gate** checks conditions that must hold before a record can be passed to the next stage. Check the properties needed to use the evidence, not just whether a parser returned a string. For Alder’s policy table, require its headings and nonempty depot and day type values. Validate the time as a clock time. Check that the source ID, revision, and applicable permissions are attached before indexing. Limit raw input sizes and parsing resources early when the source can return large or malformed documents. Unexpected failures belong in a recorded outcome, not silently in the published corpus.

The fixture uses three outcomes. **Accepted** means the record satisfies the rules checked by this gate and can enter the next stage. **Quarantine** holds a record outside the searchable collection for retry or review, with a reason and source reference. An image-only page awaiting OCR and a supported file with unknown permissions belong there. **Rejected** means this path will not process the input, for example when the connector has no support for the format. The organization can later add a parser or repair the source and deliberately reprocess it. A transient source error has its own retry policy, as in [Section 6.2](QA-6.2-connectors-and-sync.md), and should not be conflated with an unsupported document.

An accepted record can still have the wrong cutoff. A clock-shaped value such as `16:30` passes a shape check even when the page says `15:30`. Test critical fields against representative ground truth, and send uncertainty to the right workflow. For permissions, **fail closed** means that missing or unverified access metadata prevents publication. A newly invalid revision also needs a policy for the old revision. If the old policy expires, retaining it quietly as the current answer is risky. If access has been revoked, older indexed and cached copies must stop being served under the applicable authorization rule.

## Report outcomes without copying the evidence into logs

An **ingestion log** records what happened while acquiring and preparing each record. Keep the run identifier, approved source or record reference, revision, parser version, outcome, and reason. A **reason code** is a short, stable label such as `needs_ocr` used to count and route outcomes. Keep raw contents and credentials out of general logs. A repair workflow can open the restricted source through its reference when authorized. Track counts by reason and by source. A sharp rise in `invalid_cutoff_table` after a parser release has a different fix from a new set of scanned pages awaiting OCR. Baselines and blocking thresholds should be chosen from the source’s actual behavior, not copied as a universal percentage.

In the local Python 3.13 experiment, `ParsedRecord` represents an upstream parse result and its attached metadata. Check format first, then identity and access, then evidence. The gate expects access groups from the source’s verified mapping and checks that the group names are present. The cutoff-table branch verifies row shapes and values for the fixture’s narrow schema. The caller sets `expects_cutoffs` using the known source type. For the scan, `image_only` distinguishes missing OCR from a generic empty parse. Each decision becomes a JSON log line. Only the accepted outcome enters the final list. The code does not perform OCR, query an index, or implement the authorized review queue.

Run [`ch6_6_ingestion_quality_gates.py`](code/ch6_6_ingestion_quality_gates.py) from `docs/RAG/code` with `.venv/bin/python -B ch6_6_ingestion_quality_gates.py`.

```python
import json
import re
from collections import Counter
from dataclasses import dataclass


SUPPORTED_FORMATS = {"pdf", "html"}
CLOCK_TIME = re.compile(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]")


@dataclass(frozen=True)
class ParsedRecord:
    source_id: str
    revision: str
    format: str
    body: str
    access_groups: tuple[str, ...] | None
    image_only: bool = False
    expects_cutoffs: bool = False
    table: tuple[tuple[str, ...], ...] = ()


def valid_cutoff_table(table: tuple[tuple[str, ...], ...]) -> bool:
    if len(table) < 2 or table[0] != ("Depot", "Day type", "Cutoff"):
        return False
    return all(
        len(row) == 3
        and bool(row[0].strip())
        and row[1] in {"Weekday", "Holiday"}
        and bool(CLOCK_TIME.fullmatch(row[2]))
        for row in table[1:]
    )


def decide(record: ParsedRecord) -> tuple[str, str]:
    if record.format not in SUPPORTED_FORMATS:
        return "rejected", "unsupported_format"
    if not record.source_id.strip() or not record.revision.strip():
        return "quarantine", "missing_identity"
    if not record.access_groups or not all(group.strip() for group in record.access_groups):
        return "quarantine", "missing_access_mapping"
    if not record.body.strip():
        return "quarantine", "needs_ocr" if record.image_only else "empty_parse"
    if record.expects_cutoffs and not valid_cutoff_table(record.table):
        return "quarantine", "invalid_cutoff_table"
    return "accepted", "checks_passed"


def main() -> None:
    approved = (("Depot", "Day type", "Cutoff"), ("Depot A", "Weekday", "15:30"))
    invalid = (approved[0], ("Depot A", "Weekday", "25:90"))
    records = [
        ParsedRecord("handbook", "r2", "pdf", "Dispatch", ("dispatch",),
                     expects_cutoffs=True, table=approved),
        ParsedRecord("scanned-bulletin", "r1", "pdf", "", ("dispatch",), image_only=True),
        ParsedRecord("private-note", "r1", "html", "Exception details", None),
        ParsedRecord("unknown-archive", "r1", "archive", "", ("dispatch",)),
        ParsedRecord("bad-time", "r1", "pdf", "Dispatch", ("dispatch",),
                     expects_cutoffs=True, table=invalid),
    ]
    counts = Counter()
    ready = []
    for record in records:
        outcome, reason = decide(record)
        counts[outcome] += 1
        if outcome == "accepted":
            ready.append(record.source_id)
        print(json.dumps({
            "run": "sync-07", "source": record.source_id, "revision": record.revision,
            "parser": "fixture-1", "outcome": outcome, "reason": reason,
        }))

    assert ready == ["handbook"]
    assert counts == {"accepted": 1, "quarantine": 3, "rejected": 1}
    assert decide(ParsedRecord("notes", "r1", "html", "Dispatch", (" ",))) == (
        "quarantine", "missing_access_mapping"
    )
    print("Ready for indexing:", ready)


if __name__ == "__main__":
    main()
```

```text
{"run": "sync-07", "source": "handbook", "revision": "r2", "parser": "fixture-1", "outcome": "accepted", "reason": "checks_passed"}
{"run": "sync-07", "source": "scanned-bulletin", "revision": "r1", "parser": "fixture-1", "outcome": "quarantine", "reason": "needs_ocr"}
{"run": "sync-07", "source": "private-note", "revision": "r1", "parser": "fixture-1", "outcome": "quarantine", "reason": "missing_access_mapping"}
{"run": "sync-07", "source": "unknown-archive", "revision": "r1", "parser": "fixture-1", "outcome": "rejected", "reason": "unsupported_format"}
{"run": "sync-07", "source": "bad-time", "revision": "r1", "parser": "fixture-1", "outcome": "quarantine", "reason": "invalid_cutoff_table"}
Ready for indexing: ['handbook']
```

The log identifies why each record was held without exposing its body. A sync can commit progress for a quarantined record once it has durably stored a recoverable repair entry and the original cursor relationship. That lets healthy pages progress without losing the failed one. Leaving it out of the current index is only the first half of handling it. Reprocess approved fixes with the same identity and record their new disposition.

## Try it yourself

The cutter table has all three headings and a weekday row ending in `25:90`. The extractor returned nonempty text and the document has valid permissions. Should it publish?

**Solution.** No. The required value fails the clock-time check, so the record is quarantined under the cutoff-table rule. Compare the image and parsed value, recover the authoritative time, and reprocess that revision. Checking only that the cell is present would let an impossible value into retrieval.

The gate checked a handful of essential properties. [Section 6.7](QA-6.7-debugging-ingestion-failures.md) follows a shape-preserving extraction defect through search to the user-visible failure.

## Sources

- [Azure Blob Indexer](https://learn.microsoft.com/en-us/azure/search/search-how-to-index-azure-blob-storage), Microsoft Learn. Describes format support, error handling, and permission-aware ingestion.
- [Logging Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/Logging_Cheat_Sheet.html#data-to-exclude), OWASP. Covers structured security logging and excluding sensitive data.
- [Seven Failure Points When Engineering a Retrieval Augmented Generation System](https://arxiv.org/abs/2401.05856), Barnett et al., 2024. Discusses missing content and downstream failures in RAG systems.

Verified on: 2026-12-17
