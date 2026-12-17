from ch4_2_from_counts_to_transformers import MiniLMEncoder
from ch10_1_exact_vector_search import Vector, exact_top_k


CATALOG = {
    "weekday": ("r2", 4, "Depot A weekday cutoff for same-day dispatch is 15:30."),
    "holiday": ("r2", 5, "Depot A holiday orders close at 13:00."),
    "printer": ("p1", 2, "Reset the label printer when error E-4021 appears."),
    "brief": ("r2", 7, "Supervisor briefing: weekday cutoff and exceptions."),
}


def build_index(encoder: MiniLMEncoder) -> dict[str, Vector]:
    bodies = [body for _, _, body in CATALOG.values()]
    vectors = encoder.encode(bodies).tolist()
    return {name: tuple(vector) for name, vector in zip(CATALOG, vectors, strict=True)}


if __name__ == "__main__":
    encoder = MiniLMEncoder()
    index = build_index(encoder)
    question = "What is the weekday cutoff for same-day dispatch?"
    query = tuple(encoder.encode([question])[0].tolist())
    eligible = {"weekday", "holiday", "printer"}
    hits = exact_top_k(query, index, eligible, k=2)
    assert [name for name, _ in hits] == ["weekday", "holiday"]

    for name, score in hits:
        revision, page, _ = CATALOG[name]
        print(f"{name}: cosine={score:.3f}, revision={revision}, page={page}")
