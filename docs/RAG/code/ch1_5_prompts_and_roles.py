RULE = (
    "Use only the evidence supplied with the current question for depot policy. "
    "Cite a supporting passage ID. Say evidence is insufficient when applicable "
    "support is missing. Describe unresolved conflicts."
)
PASSAGE = "A-2026 | Depot A weekday dispatch cutoff: 16:00."


def format_question(question: str, passage: str | None) -> str:
    evidence = passage if passage is not None else "(No passages supplied.)"
    return f"Evidence:\n{evidence}\nQuestion:\n{question}"


def build_messages(question: str, passage: str | None) -> list[dict[str, str]]:
    return [
        {"role": "developer", "content": RULE},
        {"role": "user", "content": format_question("What is B's cutoff?", PASSAGE)},
        {"role": "assistant", "content": "The supplied evidence is insufficient."},
        {"role": "user", "content": format_question("What is A's cutoff?", PASSAGE)},
        {"role": "assistant", "content": "Depot A's weekday cutoff is 16:00 [A-2026]."},
        {"role": "user", "content": format_question(question, passage)},
    ]


def main() -> None:
    question = "Does a manager override Depot A's cutoff?"
    messages = build_messages(question, PASSAGE)
    assert messages[-1] == {"role": "user", "content": format_question(question, PASSAGE)}
    assert "(No passages supplied.)" in build_messages(question, None)[-1]["content"]
    print("Role order:", " -> ".join(message["role"] for message in messages))
    print(messages[-1]["content"])


if __name__ == "__main__":
    main()
