from ch18_alder import CHUNKS, DOCUMENTS, recall_at, searchers


def document_text(name: str) -> str:
    title, parts = DOCUMENTS[name]
    return "\n".join([title, *parts.values()])

MODEL = "claude-opus-5-6"
ASK = ("Here is the chunk we want to situate within the whole document\n"
       "<chunk>\n{chunk}\n</chunk>\n"
       "Please give a short succinct context to situate this chunk within "
       "the overall document for the purposes of improving search "
       "retrieval of the chunk. Answer only with the succinct context and "
       "nothing else.")

def request_for(document: str, chunk: str) -> dict:
    return {
        "model": MODEL,
        "max_tokens": 16000,
        "output_config": {"effort": "low"},
        "betas": ["server-side-fallback-2026-07-01"],
        "fallbacks": "default",
        "messages": [{"role": "user", "content": [
            {"type": "text",
             "text": f"<document>\n{document}\n</document>",
             "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": ASK.format(chunk=chunk)},
        ]}],
    }


if __name__ == "__main__":
    request = request_for(document_text("alder26"), CHUNKS["alder26/weekday"])
    for block in request["messages"][0]["content"]:
        print(block["text"])

def make_context(client, document: str, chunk: str) -> str:
    response = client.beta.messages.create(**request_for(document, chunk))
    if response.stop_reason != "end_turn":
        raise RuntimeError(f"no context: {response.stop_reason}")
    return "".join(block.text for block in response.content
                   if block.type == "text").strip()

from types import SimpleNamespace


class FakeClient:
    def __init__(self, reply: str, stop_reason: str = "end_turn") -> None:
        self.reply, self.stop_reason, self.seen = reply, stop_reason, []
        self.beta = SimpleNamespace(messages=self)

    def create(self, **request):
        self.seen.append(request)
        text = SimpleNamespace(type="text", text=self.reply)
        return SimpleNamespace(stop_reason=self.stop_reason, content=[text])


if __name__ == "__main__":
    client = FakeClient(" From Alder's 2026 policy. ")
    print(repr(make_context(client, "DOC", "CHUNK")))
    try:
        make_context(FakeClient("From Ald", "max_tokens"), "DOC", "CHUNK")
    except RuntimeError as error:
        print(error)

def local_contexts() -> dict[str, str]:
    from ch13_2_wiring_the_rag_pipeline import FlanGenerator

    generate = FlanGenerator()
    return {
        name: generate(
            f"Document: {document_text(name.split('/')[0])}\n"
            f"Sentence: {chunk}\n"
            "Which company and financial year is this sentence from?")
        for name, chunk in CHUNKS.items()
    }


if __name__ == "__main__":
    written = local_contexts()
    for name in ("alder25/weekday", "alder26/weekday", "birch26/returns"):
        print(f"{name:16} {written[name]!r}")
    texts = {n: f"{written[n]}. {c}" for n, c in CHUNKS.items()}
    for method, search in searchers(texts).items():
        print(f"{method:7}first {recall_at(search, 1):2}/12")

import re


def invented_numbers(context: str, document: str) -> list[str]:
    number = r"\d+(?::\d+)?"
    return sorted(set(re.findall(number, context))
                  - set(re.findall(number, document)))


if __name__ == "__main__":
    document = document_text("alder26")
    print(invented_numbers("Alder, 2025 cutoff at 16:00.", document))
    print(invented_numbers(written["alder26/weekday"], document))

def missing_terms(context: str, name: str) -> list[str]:
    title = DOCUMENTS[name][0]
    required = [title.split()[0], title.split()[-1]]  # company, year
    return [term for term in required if term not in context]


if __name__ == "__main__":
    for name in ("alder26/weekday", "birch26/returns"):
        print(f"{name:16} missing {missing_terms(written[name], name.split('/')[0])}")

TOPIC = {"weekday": "the weekday same-day cutoff",
         "holiday": "holiday order desk hours",
         "returns": "the returns window",
         "damage": "damage reporting"}


def with_context() -> dict[str, str]:
    texts = {}
    for name, chunk in CHUNKS.items():
        document, part = name.split("/")
        title = DOCUMENTS[document][0]
        texts[name] = f"From the {title}; this covers {TOPIC[part]}. {chunk}"
    return texts


if __name__ == "__main__":
    for label, texts in (("plain", CHUNKS), ("context", with_context())):
        dense = searchers(texts)["dense"]
        print(f"{label:8}dense first {recall_at(dense, 1):2}/12")

def reworded() -> dict[str, str]:
    texts = {}
    for name, chunk in CHUNKS.items():
        document, part = name.split("/")
        title = DOCUMENTS[document][0]
        company, year = title.split()[0], title.split()[-1]
        texts[name] = f"{year} {company} policy, {TOPIC[part]}. {chunk}"
    return texts


if __name__ == "__main__":
    dense = searchers(reworded())["dense"]
    print(f"reworded dense first {recall_at(dense, 1):2}/12")
