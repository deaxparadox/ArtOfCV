BASELINE = 5.7
RESULTS = {
    "contextual embeddings": 3.7,
    "+ contextual BM25": 2.9,
    "+ reranking": 1.9,
}

if __name__ == "__main__":
    for name, failure in RESULTS.items():
        relative = (BASELINE - failure) / BASELINE
        print(f"{name:22} {BASELINE}% -> {failure}%: "
              f"{BASELINE - failure:.1f} points, {relative:.0%} fewer")

from ch16_alder import CrossEncoder
from ch18_2_contextual_embeddings import with_context
from ch18_alder import CHUNKS, QUESTIONS, searchers


def reranked(search, texts, rerank, width: int = 3) -> int:
    hits = 0
    for question, needed in QUESTIONS:
        names = search(question)[:width]
        if not names:
            continue
        scores = rerank(question, [texts[n] for n in names])
        hits += max(zip(scores, names))[1] == needed
    return hits


if __name__ == "__main__":
    rerank = CrossEncoder()
    for label, texts in (("plain", CHUNKS), ("context", with_context())):
        for method, search in searchers(texts).items():
            print(f"{label:8}{method:7}"
                  f"{reranked(search, texts, rerank):2}/12")
