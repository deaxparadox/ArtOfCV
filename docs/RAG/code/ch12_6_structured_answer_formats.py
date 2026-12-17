import json


def decode_answer(raw: str, packed_labels: set[str]) -> dict:
    payload = json.loads(raw)
    if not isinstance(payload, dict) or set(payload) != {"status", "answer", "sources"}:
        raise ValueError("Unexpected answer fields")

    status, answer, sources = (payload[key] for key in ("status", "answer", "sources"))
    if status not in ("answered", "insufficient"):
        raise ValueError("Unknown answer state")
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("Supply an answer or an evidence-gap explanation")
    if not isinstance(sources, list) or any(
        not isinstance(label, str) or label not in packed_labels for label in sources
    ):
        raise ValueError("Every source must be a packed label")
    if len(set(sources)) != len(sources):
        raise ValueError("Duplicate source labels")
    if (status == "answered") != bool(sources):
        raise ValueError("Answer state and citations disagree")
    return payload


if __name__ == "__main__":
    examples = [
        ('{"status":"answered","answer":"Holiday cutoff is 13:00.","sources":["S1"]}', True),
        ('{"status":"insufficient","answer":"Sunday policy is missing.","sources":[]}', True),
        ('{"status":"answered","answer":"Holiday cutoff is 13:00.","sources":["S9"]}', False),
        ('{"status":"answered","answer":"Holiday cutoff is 13:00.","sources":[]}', False),
    ]
    for raw, should_pass in examples:
        try:
            value = decode_answer(raw, {"S1"})
        except ValueError as error:
            assert not should_pass
            print("Rejected:", error)
        else:
            assert should_pass
            print(f"{value['status']}: {value['answer']} {value['sources']}")
