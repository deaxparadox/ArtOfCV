# 2.5 Validate model outputs before the backend uses them

The application receives a complete model response. A reply claiming 16:00 has arrived with `"source_ids": "A-2026"`. The UI expects a list so it can show one link per source. If it loops over the string, it can try to build links for individual characters. Another complete reply contains a list, but cites Depot B. Alder wants code that rejects the first response for the wrong shape and the second for citing evidence outside the request.

## Turn a text response into a typed value

A **typed model** is a data structure whose fields specify the types and constraints expected at runtime by a validation library. Python type annotations help tools reason about code. By themselves, they do not check that untrusted JSON fits those annotations when the program runs. [Section 1.7](QA-1.7-structured-outputs.md) implemented a small validator by hand. Here, the Pydantic library turns typed field declarations into runtime parsing and validation.

First, the adapter checks whether the provider returned a completed answer, an explicit refusal, a tool call, or an incomplete result. If there is a completed payload to parse, `PolicyAnswer.model_validate_json(raw)` reads the JSON and creates a model instance or raises `ValidationError`. `Literal` declares the two permissible statuses. `Field(min_length=1)` rules out an empty answer at the field level. `ConfigDict(strict=True, extra="forbid")` requests strict field handling and rejects extra keys, so the schema cannot silently absorb a field such as `approved_order_id`. Strictness is type- and input-dependent in Pydantic. These examples check the behaviors that matter for Alder's string and list fields.

## Express the rule that depends on two fields

After it validates field types, Pydantic runs the method marked `@model_validator(mode="after")`. This decorator registers a check on the whole parsed answer. `self` is the validated instance. The check rejects whitespace-only answers and insists on source IDs for `answered`, while `insufficient_evidence` requires an empty list. The method returns the valid instance, so ordinary consumers receive a `PolicyAnswer` value rather than having to inspect the raw JSON again.

A separate request-level membership check compares the source IDs with `allowed_source_ids`, the actual set of authorized passages supplied for this answer. In the cross-depot fixture, shape checks pass and that set check rejects `B-2026`. Keeping this rule close to the model response boundary prevents the UI from claiming the other depot's passage was used. Membership establishes that the ID was available. It takes a further evidence check to decide whether the passage supports the claim.

Use Python 3.13 and Pydantic 2.12.5. In the virtual environment from [Section 1.1](QA-1.1-next-token-prediction.md), run this setup from `docs/RAG/code`.

```bash
mkdir -p .venv/work
TMPDIR="$PWD/.venv/work" .venv/bin/python -m pip install --no-cache-dir pydantic==2.12.5
```

Run [`ch2_5_validating_model_outputs.py`](code/ch2_5_validating_model_outputs.py) from `docs/RAG/code` with `.venv/bin/python ch2_5_validating_model_outputs.py`.

```python
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


class PolicyAnswer(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    status: Literal["answered", "insufficient_evidence"]
    answer: str = Field(min_length=1)
    source_ids: list[str]

    @model_validator(mode="after")
    def check_answer_and_sources(self) -> Self:
        if not self.answer.strip():
            raise ValueError("Answer must contain text")
        if (self.status == "answered") != bool(self.source_ids):
            raise ValueError("Only answered replies must contain sources")
        return self


def validate_reply(raw: str, allowed_source_ids: set[str]) -> PolicyAnswer:
    reply = PolicyAnswer.model_validate_json(raw)
    if not set(reply.source_ids).issubset(allowed_source_ids):
        raise ValueError("Citation outside the supplied evidence")
    return reply


def main() -> None:
    complete = '{"status":"answered","answer":"Cutoff: 16:00.","source_ids":["A-2026"]}'
    cases = [
        ("Complete", complete, "answered"),
        ("Scalar source", complete.replace('["A-2026"]', '"A-2026"'), "list_type"),
        ("Wrong depot", complete.replace("A-2026", "B-2026"), "outside_evidence"),
        ("Abstains with citation", complete.replace("answered", "insufficient_evidence"), "value_error"),
        ("Extra field", complete[:-1] + ',"approved_order_id":"order-4"}', "extra_forbidden"),
        ("Interrupted JSON", complete[:-1], "json_invalid"),
    ]
    for label, raw, expected in cases:
        try:
            reply = validate_reply(raw, {"A-2026"})
        except ValidationError as error:
            outcome = error.errors(include_input=False)[0]["type"]
        except ValueError:
            outcome = "outside_evidence"
        else:
            outcome = reply.status
        assert outcome == expected, label
        print(f"{label}: {outcome}")


if __name__ == "__main__":
    main()
```

```text
Complete: answered
Scalar source: list_type
Wrong depot: outside_evidence
Abstains with citation: value_error
Extra field: extra_forbidden
Interrupted JSON: json_invalid
```

The code reports a low-cardinality error category rather than printing the offending payload. Some validator errors include input data by default. For real tickets, log only safe error categories and field paths outside restricted diagnostic storage. A failure due to invalid JSON should result in a controlled incomplete or invalid-answer outcome. Any regeneration follows the time and duplication rules from [Section 2.3](QA-2.3-retries-timeouts-and-idempotency.md).

## Try it yourself

The model returns `"status": "insufficient_evidence"` and a populated source list containing `A-2026`. Which check rejects the reply, and why is the availability of that ID irrelevant to the result?

**Solution.** The model-wide rule rejects it because Alder's contract requires abstention replies to have an empty source list. The request-level membership check would accept that source in an answered reply. It only runs after the structure and cross-field rules pass.

One validated reply is enough for a single ticket. [Section 2.6](QA-2.6-async-batch-and-concurrency.md) handles several tickets without opening an unlimited number of requests.

## Sources

- [Pydantic 2.12: Models](https://pydantic.dev/docs/validation/2.12/concepts/models/). Documents `BaseModel`, validation entry points, and extra fields.
- [Pydantic 2.12: Strict mode](https://pydantic.dev/docs/validation/2.12/concepts/strict_mode/). Explains strictness settings and differences between validation inputs.
- [Pydantic 2.12: Validators](https://pydantic.dev/docs/validation/2.12/concepts/validators/). Defines after-validation checks on complete models.
- [Structured model outputs](https://developers.openai.com/api/docs/guides/structured-outputs). Describes provider-side schema guarantees and separate handling for refusals and incomplete outputs.

Verified on: 2026-12-16
