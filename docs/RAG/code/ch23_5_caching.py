def dollars_per_hour(requests: int, warm: bool, tokens: int = 200_000):
    plain = requests * tokens * 4.00
    writes = 1 if warm else requests
    cached = writes * tokens * 5.00 + (requests - writes) * tokens * 0.20
    return plain / 1e6, cached / 1e6


if __name__ == "__main__":
    print(dollars_per_hour(100, warm=True))
    print(dollars_per_hour(10, warm=False))


def request(library: str, question: str) -> dict:
    return {
        "model": "claude-opus-5-6", "max_tokens": 4000,
        "betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default",
        "system": [{"type": "text", "text": library,
                    "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": question}],
    }


import hashlib


def key(question: str, library: str) -> tuple[str, str]:
    version = hashlib.sha256(library.encode()).hexdigest()[:12]
    return " ".join(question.lower().split()), version


if __name__ == "__main__":
    print(key("What is  the cutoff?", "handbook v1"))
    print(key("what is the cutoff?", "handbook v2"))


from ch15_alder import Retrievers

if __name__ == "__main__":
    stored = Retrievers({"q": "What is Alder's weekday cutoff?"})
    for question in ("When is the Alder weekday cutoff?",
                     "What time must weekday orders be in at Alder?",
                     "What is Birch's weekday cutoff?",
                     "What is Alder's holiday cutoff?"):
        print(f"{stored.dense(question, 1)[0][1]:.3f}  {question}")
