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
