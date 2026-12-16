import json


def validate_reply(raw: str, available_ids: set[str]) -> dict:
    value = json.loads(raw)
    if not isinstance(value, dict) or set(value) != {"status", "answer", "source_ids"}:
        raise ValueError("Expected status, answer, and source_ids")

    status = value["status"]
    answer = value["answer"]
    source_ids = value["source_ids"]
    if status not in ("answered", "insufficient_evidence"):
        raise ValueError("Unknown status")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("Expected a nonempty answer")
    if not isinstance(source_ids, list) or any(
        not isinstance(source_id, str) for source_id in source_ids
    ):
        raise ValueError("Expected an array of source IDs")

    if status == "answered" and (not source_ids or not set(source_ids).issubset(available_ids)):
        raise ValueError("Expected citations to supplied sources")
    if status == "insufficient_evidence" and source_ids:
        raise ValueError("An abstention must have an empty source list")
    return value


def main() -> None:
    accepted = '{"status":"answered","answer":"The weekday cutoff is 16:00","source_ids":["A-2026"]}'
    cases = [
        ("Complete", accepted, True),
        ("Wrong type", accepted.replace('["A-2026"]', '"A-2026"'), False),
        ("Unknown source", accepted.replace("A-2026", "B-2026"), False),
        ("Truncated", accepted[:-1], False),
        ("Abstention", '{"status":"insufficient_evidence","answer":"I cannot confirm.","source_ids":[]}', True),
    ]
    for label, raw, expected in cases:
        try:
            value = validate_reply(raw, {"A-2026"})
        except ValueError as error:
            print(f"{label}: rejected ({error})")
            assert not expected
        else:
            print(f"{label}: accepted ({value['status']})")
            assert expected


if __name__ == "__main__":
    main()
