# 4.3 Cosine, dot product, and Euclidean distance

Alder’s vector search gives one policy a high score. The engineer changes the comparison setting from dot product to Euclidean distance, and a different policy rises to the top. Both operations received the same vectors. To decide which ranking to trust, we need to understand which feature of a vector each comparison values.

## Direction and length can disagree

Use a two-dimensional query `(1, 0)`. Three illustrative candidate vectors represent an aligned policy `(0.5, 0)`, a high-magnitude note `(2, 2)`, and a near policy `(1, 0.2)`. Think of each vector as an arrow from the origin. The aligned policy points straight along the query and is shorter. The high-magnitude note has the largest projection along the horizontal axis, but it also extends far upward. The near policy ends just above the query tip.

The **dot product** multiplies coordinates pairwise and sums them. With query `(1, 0)`, it reads the first coordinate, so the note with `(2, 2)` wins with 2. The **Euclidean distance** measures the straight-line distance between the tips, as in [Section 4.1](QA-4.1-meaning-as-geometry.md). The near policy wins because its tip is only 0.2 units away. **Cosine similarity** takes the dot product and divides it by the lengths of both vectors. The length, or **L2 norm**, is the square root of the sum of squared coordinates. This division makes the cosine depend on the angle alone. The short aligned policy wins with cosine 1 because it points in the same direction as the query.

| Measure | What influences it | Best raw vector in the example |
|---|---|---|
| Dot product | Alignment and both vector lengths | High-magnitude note |
| Euclidean distance | Separation between the tips | Near policy |
| Cosine similarity | Angle between nonzero vectors | Aligned policy |

Cosine ranges from −1 to 1 for real nonzero vectors. A value near zero means the vectors are nearly perpendicular. It does not by itself establish that the passages are unrelated in a particular task. Cosine and length normalization are undefined for a zero vector. If the encoder returns one, handle it explicitly as an invalid or missing representation before indexing.

## When the three rankings agree

**L2 normalization** divides a nonzero vector by its L2 norm to give a unit vector, one with length 1. If both the query and every document are unit vectors, the dot product is already the cosine. Expand the square of the Euclidean distance by applying `(a - b)^2 = a^2 + b^2 - 2ab` to each coordinate. The sum of coordinate squares for each unit vector is 1. What remains is:

```text
squared Euclidean distance = 2 - 2 * dot(query, doc)
```

A larger dot score now implies a smaller distance. The three rules yield the same ranking, although their numbers and the appropriate filters on those numbers still differ. Taking square roots preserves Euclidean order. For one fixed nonzero query, the rankings already agree if all candidates have the same positive norm, even when the query has a different norm. The norms then contribute the same constants to each comparison. With unequal document lengths, agreement is no longer guaranteed.

Use the comparison and input normalization documented for the embedding model and index. If a model was trained to use unnormalized inner products, length may carry a learned signal. For [Section 4.2’s MiniLM implementation](QA-4.2-from-counts-to-transformers.md), which explicitly normalizes outputs, dot product compares the normalized vectors as cosine. Changing that preprocessing also changes what is compatible with existing stored vectors.

## Trace the three rankings in Python

Use Python 3.13 and the squared-distance helper from [Section 4.1](QA-4.1-meaning-as-geometry.md). `dot` pairs coordinates and multiplies them. `math.hypot(*vector)` unpacks the coordinates and computes their Euclidean length. The function `unit` rejects a zero length before dividing. `cosine` can then call `dot` on the two unit vectors. Sort by the largest score for dot product and cosine, and by the smallest score for distance. The experiment holds the query and documents fixed and changes first the scoring rule, then whether the candidate vectors are normalized.

Run [`ch4_3_similarity_measures.py`](code/ch4_3_similarity_measures.py) from `docs/RAG/code` with `.venv/bin/python -B ch4_3_similarity_measures.py`.

```python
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
```

```text
Raw dot: ['large', 'near', 'aligned']
Raw cosine: ['aligned', 'near', 'large']
Raw Euclidean: ['near', 'aligned', 'large']
Unit vectors, all three: ['aligned', 'near', 'large']
```

The printed lists show that this example gives three different winners on raw vectors. The assertions check both the normalized ranking and the exact squared-distance relationship up to floating-point tolerance. A production index also needs agreement on whether its reported L2 distance is squared, how its scores are ordered, and where threshold decisions are applied.

## Try it yourself

Only the query is normalized. The note still has magnitude much larger than the short aligned policy. Does that make a dot-product index behave like cosine?

**Solution.** No. Scaling the same query by a positive constant multiplies every dot score by that constant. The document magnitudes still vary. Normalize the documents too, or use an index that computes cosine for the actual query and document vectors.

These comparisons are fast once the vectors exist. [Section 4.4](QA-4.4-bi-encoders-and-cross-encoders.md) explains why candidate search often uses independent vectors and a separate step to judge each query–passage pair.

## Sources

- [Faiss: MetricType and distances](https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances). Defines squared L2 reporting, inner product search, and cosine equivalence for normalized vectors.
- [Python 3.13: Mathematical functions](https://docs.python.org/3.13/library/math.html#math.hypot). Documents calculating a vector’s Euclidean norm with `hypot`.

Verified on: 2026-12-16
