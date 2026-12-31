from ch18_2_contextual_embeddings import with_context
from ch18_alder import CHUNKS, recall_at, searchers

plain, context = searchers(CHUNKS), searchers(with_context())

if __name__ == "__main__":
    for k in (1, 2, 3):
        print(f"k={k}: plain {recall_at(plain['hybrid'], k):2}/12   "
              f"context {recall_at(context['hybrid'], k):2}/12")

def evidence(names: list[str], texts: dict[str, str]) -> str:
    return "\n".join(f"[{name}] {texts[name]}" for name in names)


if __name__ == "__main__":
    question = "What is the same-day order cutoff at Alder for 2026?"
    top = plain["hybrid"](question)[:3]
    print(evidence(top, CHUNKS))
