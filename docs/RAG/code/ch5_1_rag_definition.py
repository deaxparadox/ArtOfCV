import json
import re


POLICY_LINE = re.compile(
    r"\[([A-Z0-9-]+)\] Depot A weekday dispatch cutoff is (\d{2}:\d{2})\."
)
QUESTION = "What is Depot A's weekday cutoff?"


def lookup(records: dict[str, str], source_id: str) -> list[tuple[str, str]]:
    passage = records.get(source_id)
    return [] if passage is None else [(source_id, passage)]


def render_prompt(question: str, evidence: list[tuple[str, str]]) -> str:
    lines = [f"Question: {json.dumps(question)}", "Sources:"]
    for source_id, text in evidence:
        if not re.fullmatch(r"[A-Z0-9-]+", source_id) or text.splitlines() != [text]:
            raise ValueError("The fixture expects one-line passages with simple IDs")
        lines.append(f"[{source_id}] {text}")
    return "\n".join(lines)


def fixture_generate(prompt: str) -> str:
    for line in prompt.splitlines()[2:]:
        match = POLICY_LINE.fullmatch(line)
        if match:
            source_id, cutoff = match.groups()
            return json.dumps({
                "status": "answered",
                "answer": f"The weekday cutoff is {cutoff}.",
                "source_ids": [source_id],
            })
    return json.dumps({
        "status": "insufficient_evidence",
        "answer": "There is no applicable cutoff in the supplied sources.",
        "source_ids": [],
    })


def main() -> None:
    records = {
        "A-2026": "Depot A weekday dispatch cutoff is 16:00.",
        "A-2026-R2": "Depot A weekday dispatch cutoff is 15:30.",
    }
    for source_id, expected in [("A-2026", "16:00"), ("A-2026-R2", "15:30"), ("missing", None)]:
        evidence = lookup(records, source_id)
        reply = json.loads(fixture_generate(render_prompt(QUESTION, evidence)))
        if expected is None:
            assert reply["status"] == "insufficient_evidence"
            assert reply["source_ids"] == []
        else:
            assert reply["status"] == "answered"
            assert expected in reply["answer"]
            assert reply["source_ids"] == [source_id]
        print(f"{source_id}: {reply['answer']} {reply['source_ids']}")

    multiline_question = QUESTION + "\nCan you cite the weekday rule?"
    assert len(render_prompt(multiline_question, []).splitlines()) == 2


if __name__ == "__main__":
    main()
