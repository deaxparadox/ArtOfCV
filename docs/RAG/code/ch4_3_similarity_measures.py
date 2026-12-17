from math import hypot, isclose

from ch4_1_meaning_as_geometry import squared_distance


def dot(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    return sum(left * right for left, right in zip(a, b, strict=True))


def unit(vector: tuple[float, ...]) -> tuple[float, ...]:
    length = hypot(*vector)
    if length == 0:
        raise ValueError("Zero vectors have no direction")
    return tuple(value / length for value in vector)


def cosine(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    return dot(unit(a), unit(b))


def main() -> None:
    query = (1.0, 0.0)
    raw = {"aligned": (0.5, 0.0), "large": (2.0, 2.0), "near": (1.0, 0.2)}
    by_dot = sorted(raw, key=lambda name: -dot(query, raw[name]))
    by_cosine = sorted(raw, key=lambda name: -cosine(query, raw[name]))
    by_distance = sorted(raw, key=lambda name: squared_distance(query, raw[name]))

    assert by_dot[0] == "large"
    assert by_cosine[0] == "aligned"
    assert by_distance[0] == "near"

    query = unit(query)
    normalized = {name: unit(vector) for name, vector in raw.items()}
    unit_dot = sorted(normalized, key=lambda name: -dot(query, normalized[name]))
    unit_l2 = sorted(normalized, key=lambda name: squared_distance(query, normalized[name]))
    assert unit_dot == unit_l2 == by_cosine
    for vector in normalized.values():
        assert isclose(squared_distance(query, vector), 2 - 2 * dot(query, vector), abs_tol=1e-12)

    try:
        cosine(query, (0.0, 0.0))
    except ValueError:
        pass
    else:
        raise AssertionError("Zero-vector cosine should fail")

    print("Raw dot:", by_dot)
    print("Raw cosine:", by_cosine)
    print("Raw Euclidean:", by_distance)
    print("Unit vectors, all three:", unit_dot)


if __name__ == "__main__":
    main()
