from ch18_2_contextual_embeddings import with_context
from ch18_alder import CHUNKS, recall_at, searchers, title_context

SUMMARY = "Dispatch rules covering cutoffs, holidays, returns and damage."
QUESTION_FOR = {
    "weekday": "What time is the same-day order cutoff?",
    "holiday": "When does the order desk close on holidays?",
    "returns": "How long do customers have to return goods?",
    "damage": "How quickly must damage be reported?",
}
VARIANTS = {
    "plain": CHUNKS,
    "summary": {n: f"{SUMMARY} {t}" for n, t in CHUNKS.items()},
    "questions": {n: f"{QUESTION_FOR[n.split('/')[1]]} {t}"
                  for n, t in CHUNKS.items()},
    "title": title_context(),
    "context": with_context(),
}

if __name__ == "__main__":
    print(f"{'':10}{'dense':>6}{'bm25':>6}{'hybrid':>8}")
    for label, texts in VARIANTS.items():
        search = searchers(texts)
        print(f"{label:10}" + "".join(
            f"{recall_at(search[m], 1):>{w}}"
            for m, w in (("dense", 6), ("bm25", 6), ("hybrid", 8))))
