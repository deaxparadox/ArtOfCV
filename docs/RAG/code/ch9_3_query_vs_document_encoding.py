def prepare_query(question: str) -> str:
    if not question.strip():
        raise ValueError("Question is empty")
    return f"query: {question}"


def prepare_passage(body: str, heading: str = "") -> str:
    if not body.strip():
        raise ValueError("Passage is empty")
    content = f"{heading}\n{body}" if heading else body
    return f"passage: {content}"


if __name__ == "__main__":
    question = "À quelle heure les commandes ferment-elles en semaine ?"
    body = "Weekday orders close at 15:30."
    query = prepare_query(question)
    passage = prepare_passage(body, "Depot A / Dispatch")
    assert query == "query: À quelle heure les commandes ferment-elles en semaine ?"
    assert passage == "passage: Depot A / Dispatch\nWeekday orders close at 15:30."
    assert prepare_passage(body) == "passage: Weekday orders close at 15:30."
    print(query)
    print(passage)
    print("Citation body:", body)
