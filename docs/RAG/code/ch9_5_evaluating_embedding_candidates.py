from ch3_3_inverted_index import build_index
from ch3_5_bm25 import bm25
from ch4_2_from_counts_to_transformers import MiniLMEncoder


CORPUS = {
    "weekday": "Depot A weekday orders close at 15:30 for same-day dispatch.",
    "holiday": "Depot A holiday orders close at 13:00.",
    "printer-reset": "E-4021: restart the label printer and check its connection.",
    "printer-jam": "E-4022: clear the paper jam in the label printer.",
    "pickup": "The carrier collects loaded vans at 17:00.",
}
QUERIES = [
    ("paraphrase", "How late can I buy something and have it go out today?", "weekday"),
    ("holiday", "Depot A holiday cutoff", "holiday"),
    ("exact-code", "E-4021", "printer-reset"),
    ("French", "À quelle heure le transporteur vient-il chercher les colis ?", "pickup"),
]


def ordered(scores: dict[str, float]) -> list[str]:
    return sorted(scores, key=lambda doc_id: (-scores[doc_id], doc_id))


def top_hit(ranked: list[str], expected: str) -> int:
    return int(expected in ranked[:1])


if __name__ == "__main__":
    ids = list(CORPUS)
    index, lengths = build_index(CORPUS)
    encoder = MiniLMEncoder()
    passages = encoder.encode(list(CORPUS.values()))
    questions = encoder.encode([query for _, query, _ in QUERIES])
    bm25_hits = dense_hits = 0

    for (slice_name, query, expected), vector in zip(QUERIES, questions, strict=True):
        lexical = ordered(bm25(index, lengths, query))
        dense = ordered(dict(zip(ids, passages @ vector, strict=True)))
        bm25_hits += top_hit(lexical, expected)
        dense_hits += top_hit(dense, expected)
        first_lexical = lexical[0] if lexical else "(none)"
        print(f"{slice_name}: expected={expected}, BM25={first_lexical}, MiniLM={dense[0]}")

    assert top_hit([], "weekday") == 0
    assert ordered({"weekday": 0.8, "holiday": 0.8}) == ["holiday", "weekday"]
    print(f"Hit@1: BM25={bm25_hits}/{len(QUERIES)}, MiniLM={dense_hits}/{len(QUERIES)}")
