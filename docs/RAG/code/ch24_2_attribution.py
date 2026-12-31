import re

from ch24_alder import SOURCES, Entailment

ANSWER = ("Weekday orders close at 15:30. [S1] "
          "Refrigerated goods must be ordered before 12:00 [S2, S9].")


def cited(answer: str) -> list[tuple[str, list[str]]]:
    tidy = re.sub(r"\.\s*((?:\[[^\]]*\]\s*)+)", r" \1. ", answer)
    out = []
    for sentence in re.split(r"(?<=\.)\s+", tidy.strip()):
        labels = [x for group in re.findall(r"\[([^\]]*)\]", sentence)
                  for x in re.findall(r"S\d+", group)]
        claim = re.sub(r"\s*\[[^\]]*\]", "", sentence)
        out.append((claim.replace(" .", "."), labels))
    return out


if __name__ == "__main__":
    for claim, labels in cited(ANSWER):
        unknown = [x for x in labels if x not in SOURCES]
        print(claim, labels, "unknown:", unknown)


def quote_ok(label: str, quote: str) -> bool:
    whole = rf"(?<!\w){re.escape(quote)}(?!\w|:\d)"
    return (len(quote.split()) >= 3
            and re.search(whole, SOURCES.get(label, "")) is not None)


if __name__ == "__main__":
    print(quote_ok("S2", "ordered before 12:00"))
    print(quote_ok("S2", "ordered before 15:30"))
    print(quote_ok("S2", "ordered before 1"))
    print(quote_ok("S2", "12:00"))


entail = Entailment()


def link(sentence: str, threshold: float = 0.5) -> str | None:
    scores = {name: entail(text, sentence)["entailment"]
              for name, text in SOURCES.items()}
    best = max(scores, key=scores.get)  # name with the highest score
    return best if scores[best] >= threshold else None


if __name__ == "__main__":
    for sentence in ("Returns need an unopened box.",
                     "Refunds arrive within 10 days of receipt.",
                     "Refrigerated goods can be ordered until 15:30.",
                     "Alder has two depots."):
        print(link(sentence), sentence)


def document(label: str) -> dict:
    return {"type": "document", "title": label,
            "source": {"type": "text", "media_type": "text/plain",
                       "data": SOURCES[label]},
            "citations": {"enabled": True}}


def ask(client, question: str):
    blocks = [document(label) for label in SOURCES]
    blocks.append({"type": "text", "text": question})
    return client.beta.messages.create(
        model="claude-opus-5-6", max_tokens=4000,
        betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        messages=[{"role": "user", "content": blocks}])


def pointers(content) -> list[tuple[str, str]]:
    return [(c.document_title, c.cited_text)
            for block in content if block.type == "text"
            for c in (block.citations or [])]


if __name__ == "__main__":
    from types import SimpleNamespace as NS

    block = NS(type="text", citations=[NS(document_title="S2",
                                          cited_text=SOURCES["S2"])])
    reply = NS(stop_reason="end_turn", content=[block])
    fake = NS(beta=NS(messages=NS(create=lambda **_: reply)))
    response = ask(fake, "When must refrigerated goods be ordered?")
    if response.stop_reason == "end_turn":
        print(pointers(response.content))
