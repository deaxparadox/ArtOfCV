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
