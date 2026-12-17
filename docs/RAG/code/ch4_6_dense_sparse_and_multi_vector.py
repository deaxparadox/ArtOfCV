from ch4_3_similarity_measures import dot


def sparse_dot(query: dict[str, float], document: dict[str, float]) -> float:
    return sum(weight * document.get(term, 0.0) for term, weight in query.items())


def maxsim(
    query_vectors: tuple[tuple[float, ...], ...],
    document_vectors: tuple[tuple[float, ...], ...],
) -> float:
    if not document_vectors:
        raise ValueError("MaxSim needs at least one document vector")
    return sum(max(dot(q, d) for d in document_vectors) for q in query_vectors)


def main() -> None:
    query_terms = {"weekday": 1.0, "cutoff": 1.0}
    weekday_terms = {"weekday": 0.6, "cutoff": 0.8}
    holiday_terms = {"holiday": 0.6, "cutoff": 0.8}
    sparse_weekday = sparse_dot(query_terms, weekday_terms)
    sparse_holiday = sparse_dot(query_terms, holiday_terms)

    query = ((1.0, 0.0), (0.0, 1.0))
    weekday = ((0.8, 0.6), (0.6, 0.8))
    holiday = ((0.0, 1.0), (0.0, 1.0))
    assert sparse_weekday > sparse_holiday
    assert maxsim(query, weekday) == 1.6
    assert maxsim(query, holiday) == 1.0
    assert maxsim(query, holiday * 3) == 1.0
    print(f"Sparse scores: weekday={sparse_weekday:.1f}, holiday={sparse_holiday:.1f}")
    print(f"MaxSim scores: weekday={maxsim(query, weekday):.1f}, holiday={maxsim(query, holiday):.1f}")


if __name__ == "__main__":
    main()
