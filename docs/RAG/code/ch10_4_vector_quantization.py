Vector = tuple[float, ...]


def squared_distance(left: Vector, right: Vector) -> float:
    return sum((a - b) ** 2 for a, b in zip(left, right, strict=True))


def sign_code(vector: Vector) -> int:
    return sum(1 << i for i, value in enumerate(vector) if value >= 0)


if __name__ == "__main__":
    query = (0.99, 0.10)
    vectors = {"weekday": (1.0, -0.02), "carrier": (0.2, 0.8)}
    query_code = sign_code(query)
    distances = {name: squared_distance(query, v) for name, v in vectors.items()}
    binary_distances = {
        name: (query_code ^ sign_code(v)).bit_count()
        for name, v in vectors.items()
    }

    exact = sorted(vectors, key=lambda name: (distances[name], name))
    candidates = sorted(vectors, key=lambda name: (binary_distances[name], name))
    assert exact == ["weekday", "carrier"]
    assert candidates == ["carrier", "weekday"]

    for name in exact:
        print(f"{name}: squared={distances[name]:.4f}, Hamming={binary_distances[name]}")
    for limit in (1, 2):
        best = min(candidates[:limit], key=lambda name: (distances[name], name))
        assert best == ("carrier" if limit == 1 else "weekday")
        print(f"Rescore {limit}: {best}")
