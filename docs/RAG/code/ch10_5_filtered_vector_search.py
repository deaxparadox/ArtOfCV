from ch10_1_exact_vector_search import exact_top_k


if __name__ == "__main__":
    vectors = {
        "birch-weekday": (1.0, 0.0),
        "supervisor": (0.96, 0.28),
        "weekday": (0.8, 0.6),
        "carrier": (0.6, 0.8),
    }
    query = (1.0, 0.0)
    eligible = {"weekday", "carrier"}
    exact = [name for name, _ in exact_top_k(query, vectors, eligible, 2)]
    print("Exact over eligible rows:", exact)
    assert exact == ["weekday", "carrier"]

    for budget in (2, 3, 4):
        pool = exact_top_k(query, vectors, set(vectors), budget)
        visible = [name for name, _ in pool if name in eligible][:2]
        recall = len(set(visible) & set(exact)) / len(exact)
        assert len(visible) == budget - 2
        print(f"Global pool {budget}: {visible}, recall@2={recall:.1f}")
