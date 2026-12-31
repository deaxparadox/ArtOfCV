import re

from ch21_alder import NOTES

PATTERNS = [
    (r"(.+) was shipped by (.+)\.", "shipped_by"),
    (r"(.+) operates from (.+)\.", "operates_from"),
    (r"(.+) uses (.+)\.", "uses"),
    (r"(.+) runs firmware from (.+)\.", "firmware_from"),
    (r"(.+) released (.+)\.", "released"),
    (r"(.+) ships chilled goods from (.+)\.", "ships_from"),
    (r"(.+) is managed by (.+)\.", "managed_by"),
    (r"(.+) is a trading name of (.+)\.", "alias_of"),
    (r"(.+) was delayed by (.+)\.", "delayed_by"),
]


def extract(text: str) -> tuple[str, str, str] | None:
    for pattern, relation in PATTERNS:
        match = re.fullmatch(pattern, text)
        if match:
            return match[1], relation, match[2]
    return None


if __name__ == "__main__":
    print(extract(NOTES["n02"]))
    print(extract("Nordline works out of Depot B."))
    print(sum(extract(t) is not None for t in NOTES.values()), "of", len(NOTES))


import json

SHAPE = {
    "type": "object",
    "properties": {"triples": {"type": "array", "items": {
        "type": "object",
        "properties": {key: {"type": "string"}
                       for key in ("head", "relation", "tail")},
        "required": ["head", "relation", "tail"],
        "additionalProperties": False}}},
    "required": ["triples"],
    "additionalProperties": False,
}


def extract_with_model(client, text: str) -> list[dict]:
    allowed = ", ".join(relation for _, relation in PATTERNS)
    response = client.beta.messages.create(
        model="claude-opus-5-6",
        max_tokens=4000,
        output_config={"effort": "low",
                       "format": {"type": "json_schema", "schema": SHAPE}},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        system=f"Extract facts as triples. Relations: {allowed}.",
        messages=[{"role": "user", "content": text}],
    )
    if response.stop_reason != "end_turn":
        raise RuntimeError(f"no triples: {response.stop_reason}")
    body = "".join(b.text for b in response.content if b.type == "text")
    return json.loads(body)["triples"]


from types import SimpleNamespace as NS


def grounded(triple: dict, text: str) -> bool:
    low = text.lower()
    return all(triple[k].lower() in low for k in ("head", "tail"))


def fake_client(payload: dict):
    block = NS(type="text", text=json.dumps(payload))
    reply = NS(stop_reason="end_turn", content=[block])
    return NS(beta=NS(messages=NS(create=lambda **request: reply)))


if __name__ == "__main__":
    text = "Nordline works out of Depot B."
    reply = {"triples": [
        {"head": "Nordline", "relation": "operates_from", "tail": "Depot B"},
        {"head": "Nordline", "relation": "managed_by", "tail": "Tomas Berg"},
    ]}
    for triple in extract_with_model(fake_client(reply), text):
        print(grounded(triple, text), triple["relation"], triple["tail"])


from ch4_2_from_counts_to_transformers import MiniLMEncoder

NAMES = ["Depot A", "Depot B", "Nordline", "Nordline Freight",
         "NL Freight", "Kestrel Systems", "Kestrel Foods"]

if __name__ == "__main__":
    vectors = MiniLMEncoder().encode(NAMES)
    scores = vectors @ vectors.T
    pairs = sorted(((float(scores[i, j]), NAMES[i], NAMES[j])
                    for i in range(len(NAMES)) for j in range(i)),
                   reverse=True)
    for score, a, b in pairs[:4]:
        print(f"{score:.2f}  {a} / {b}")


ALIASES = {"NL Freight": "Nordline",         # stated in note n14
           "Nordline Freight": "Nordline"}   # approved by a person


def canonical(name: str) -> str:
    return ALIASES.get(name, name)


def build(notes: dict[str, str] = NOTES) -> list[tuple]:
    triples = []
    for note, text in notes.items():
        found = extract(text)
        if found and found[1] != "alias_of":
            head, relation, tail = found
            triples.append((canonical(head), relation,
                            canonical(tail), note))
    return triples


TRIPLES = build()

if __name__ == "__main__":
    print(len(TRIPLES), "triples")
    for triple in TRIPLES:
        if triple[2] == "Nordline":
            print(triple)
