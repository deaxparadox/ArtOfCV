# 2.8 Reproducibility, request records, and replay

Alder's nightly evaluation starts promising dispatch after the cutoff again. The dashboard only recorded the label `alder-latest` and the text “evaluation failed.” The team cannot tell whether a model alias changed, the new prompt was loaded, or retrieval returned the old handbook. To investigate the regression, capture enough information at each boundary to replay the decision.

## Record what could have changed the answer

A **model alias** is a name that can be redirected to a different version. A **snapshot** is an identified model revision offered by a provider. **Pinning** means asking for that exact revision when the provider supports it. Record the requested model and the returned model identifier, when reported. Also preserve the prompt's version and actual release artifact, decoding settings, tool and output schema versions, passages and their order, and the source or index version. A request can change even if the question and model stay the same. If the assistant fetched a policy via [tool calling](QA-1.8-tool-calling.md), reproduction can depend on the result the tool supplied during the original attempt.

A random **seed** initializes a pseudo-random generator. In [Section 2.3](QA-2.3-retries-timeouts-and-idempotency.md), a local seed lets the fixture repeat its jitter schedule. Model providers differ in whether they accept a sampling seed, what it controls, and what they guarantee. A documented best-effort seed can reduce sampling variation, while infrastructure changes and other sources of nondeterminism can still change results. If a provider documents a backend revision or fingerprint field, capture it when available to help spot a change. For behavioral evaluations, check properties such as “cites the current Depot A policy and does not promise same-day dispatch after 16:00.” Exact text equality can be useful when checking the serialization or parser around a fixed response.

## Keep a routine record and a restricted replay fixture

A **trace ID** groups events that belong to one run. Alder's regular application log can record that ID, the provider request ID, model, component versions, completion status, usage counts, and elapsed time. Include document version references only where the logging system is allowed to store them. Never log authorization headers or secret keys. Questions, policy excerpts, and outputs can contain personal or sensitive material. For an investigation that needs them, keep a permitted and access-controlled copy with a defined retention period, or use a synthetic fixture that reproduces the failure. Redaction changes the input when it removes evidence, so label which kind of reproduction you performed.

The two kinds of replay answer different questions. In **offline replay**, feed a saved model output back through the parser or UI. This isolates local behavior from model variability. In a **live rerun**, send reconstructed inputs to the selected model. Compare output properties and usage over repeated runs, especially if the model version or settings changed. A matching request record helps establish what you held fixed. It does not guarantee an identical answer.

## Reuse an exact fixture only when its request still matches

The Python 3.13 example has a synthetic request and response. `request_key` serializes the request with keys sorted and spaces removed, encodes it as UTF-8, and computes a SHA-256 digest. A **digest** is a fixed-length representation of the input used here as a lookup key. Sorting keys makes these ordinary JSON objects compare independently of Python dictionary insertion order. The array of evidence IDs stays ordered because ranking can affect the prompt. This is a serialization convention for the fixture, not a general canonical JSON specification. Treat hashes of private or predictable inputs as sensitive too. Hashing alone does not anonymize them.

`recordings` maps the request key to a known response. The reordered dictionary matches the original key, so `replay` loads that response. The second request swaps `A-2026-v3` for `A-2026-v2`. The key changes, and looking it up raises `KeyError` rather than silently using the old recording. In production, capture the exact rendered request and response when authorized. A list of version IDs is sufficient for this fixture only because they identify the synthetic evidence used in the example.

Run [`ch2_8_reproducibility_and_replay.py`](code/ch2_8_reproducibility_and_replay.py) from `docs/RAG/code` with `.venv/bin/python ch2_8_reproducibility_and_replay.py`.

```python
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
```

```text
Same fields, reordered: True
Saved answer: The weekday cutoff is 16:00.
Changed evidence: no matching recording
```

## Try it yourself

The saved request uses the same prompt and model as a live rerun. The model now cites the holiday bulletin first. The citation is allowed, but the answer is wrong about when the bulletin applies. What do you compare?

**Solution.** Compare the ordered excerpts and their versions, the query date and timezone, all generation settings, and any tool results. If those agree, use the saved response to verify how your validator and UI handled the original result, then run the model several times from the reconstructed input and score the date rule. Separate the measured variation from any difference caused by changed evidence or model configuration.

Alder can now say which policy the service supplied, which model saw it, and where the answer failed. The next question is how to find the applicable passage when the backend has thousands of pages instead of one data endpoint. [Chapter 3](README.md#chapter-3-information-retrieval-basics-search-before-vectors) starts with keyword search.

## Sources

- [OpenAI API Reference: Backwards compatibility](https://developers.openai.com/api/reference/overview#backwards-compatibility). Describes model snapshot variability and version pinning.
- [How to make your completions outputs consistent with the new seed parameter](https://developers.openai.com/cookbook/examples/reproducible_outputs_with_the_seed_parameter), OpenAI Cookbook, November 2023. An archived example of best-effort seeding for specific Chat Completions models at that time.
- [OWASP Logging Cheat Sheet: Data to exclude](https://cheatsheetseries.owasp.org/cheatsheets/Logging_Cheat_Sheet.html#data-to-exclude). Describes sensitive data exclusions and controls for application records.
- [Python 3.13: hashlib](https://docs.python.org/3.13/library/hashlib.html). Documents the SHA-256 digest used by the replay fixture.

Verified on: 2026-12-16
