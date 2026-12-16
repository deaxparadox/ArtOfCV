import json
from hashlib import sha256


def request_key(request: dict) -> str:
    encoded = json.dumps(
        request, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


def replay(request: dict, recordings: dict[str, str]) -> dict:
    return json.loads(recordings[request_key(request)])


def main() -> None:
    original = {
        "model": "alder-demo-2026-12-01",
        "prompt": "Use supplied evidence and cite the applicable policy.",
        "question": "Can Depot A ship a weekday order received at 16:05?",
        "source_versions": ["A-2026-v3", "carrier-v1"],
        "max_output_tokens": 60,
    }
    answer = '{"status":"answered","answer":"The weekday cutoff is 16:00.","source_ids":["A-2026"]}'
    recordings = {request_key(original): answer}

    reordered = dict(reversed(list(original.items())))
    same_key = request_key(reordered) == request_key(original)
    assert same_key
    print("Same fields, reordered:", same_key)
    response = replay(reordered, recordings)
    assert response["source_ids"] == ["A-2026"]
    print("Saved answer:", response["answer"])

    changed = {**original, "source_versions": ["A-2026-v2", "carrier-v1"]}
    try:
        replay(changed, recordings)
    except KeyError:
        print("Changed evidence: no matching recording")
    else:
        raise AssertionError("Changed evidence must not reuse the old recording")


if __name__ == "__main__":
    main()
