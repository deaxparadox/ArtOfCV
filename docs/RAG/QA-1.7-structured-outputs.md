# 1.7 Structured outputs and checks at the application boundary

The support UI wants to render the answer and its source separately. “Depot A closes at 16:00, per the handbook” looks fine on screen, but the UI cannot reliably extract the citation. The team asks for a machine-readable response. The first one contains cleanly formatted data with a source ID the application never supplied.

## Three separate questions about a response

**JSON**, short for JavaScript Object Notation, is a text format for structured values such as objects, arrays, strings, and booleans. The application can parse a JSON object into a Python dictionary and use a particular key. With ordinary text generation, saying “return JSON” still allows prose around it, missing delimiters, or a cut-off object. Some APIs offer **JSON mode**, a mode designed to make completed output valid JSON. Syntactically valid JSON can still be an array or contain the wrong fields.

A **schema** describes permitted structure and values. Alder wants an object containing `status`, `answer`, and `source_ids`. The first field must be either `answered` or `insufficient_evidence`. The answer is a nonempty string and source IDs are an array of strings. **Schema-constrained decoding** restricts generation according to a supported schema. Conceptually, after the model has started the object and reached the value for `status`, allowed continuations are limited to those compatible with one of the declared options. The model still chooses among allowed continuations. Providers differ in the schema features they support. For OpenAI's Structured Outputs, handle refusals and incomplete responses before assuming the completed normal output matches the schema.

| Check | Example of a failure it catches |
|---|---|
| JSON syntax | The response ends halfway through the object. |
| Schema shape | `source_ids` is one string instead of an array. |
| Application rule | Source `B-2026` was never supplied for this request. |
| Evidence support | Source `A-2026` says 16:00, but the answer says 18:00. |

The UI needs the first three checks to know how to handle a response. A grounded answer needs the fourth. A structurally valid response can carry a valid citation ID and still misstate the cited passage.

## Build a small response validator

Use Python 3.13 and simulated model responses. First, `json.loads` parses the JSON string and raises `JSONDecodeError` on malformed input. The `set(value)` comparison checks that a dictionary has exactly the required keys. The type checks make sure the answer can be displayed and the sources can be iterated as IDs. Then apply request-specific rules. For `answered`, require a nonempty source list and use `issubset` to verify that every cited ID was supplied. For `insufficient_evidence`, require an empty source list.

This local validator explicitly checks Alder's small contract. It does not implement a general JSON Schema parser, call a hosted model, or determine whether the cited text entails the answer. Its checker expects the caller to have handled refusals or incomplete API responses.

Run [`ch1_7_structured_outputs.py`](code/ch1_7_structured_outputs.py) from `docs/RAG/code` with `.venv/bin/python ch1_7_structured_outputs.py`.

```python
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
```

```text
Complete: accepted (answered)
Wrong type: rejected (Expected an array of source IDs)
Unknown source: rejected (Expected citations to supplied sources)
Truncated: rejected (Expecting ',' delimiter: line 1 column 84 (char 83))
Abstention: accepted (insufficient_evidence)
```

In the third case, syntax and shape both pass. The application rejects the cited B passage because the only supplied ID was `A-2026`. Notice when the comparison happens. If the code rendered the answer immediately after parsing, it would present a citation before establishing that the link belongs to the request.

## Try it yourself

Change the accepted answer to “The weekday cutoff is 18:00” and leave the valid A citation in place. What will the example do?

**Solution.** It will accept the response because it checks shape and source membership. To catch the incorrect time, add a check against the cited passage. In this fixed example, the policy time can come from a typed authoritative record. General passages may require a claim-by-claim support check and separate evaluation of that check's errors.

The contract gives the application fields it can safely inspect. [Section 1.8](QA-1.8-tool-calling.md) uses the same idea for a different payload, a request from the model to look up a policy.

## Sources

- [Structured model outputs](https://developers.openai.com/api/docs/guides/structured-outputs). Distinguishes JSON mode from schema-constrained output and covers refusals and incomplete responses.
- [JSON Schema reference: Objects](https://json-schema.org/understanding-json-schema/reference/object). Explains properties, required fields, and extra properties.
- [Python 3.13: JSON encoder and decoder](https://docs.python.org/3.13/library/json.html). Documents `json.loads` and `JSONDecodeError`.

Verified on: 2026-12-16
