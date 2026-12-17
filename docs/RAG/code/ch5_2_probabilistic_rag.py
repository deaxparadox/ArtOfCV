from math import isclose, prod


def mix(weights: tuple[float, ...], likelihoods: tuple[float, ...]) -> float:
    return sum(weight * value for weight, value in zip(weights, likelihoods, strict=True))


def sequence_likelihood(
    weights: tuple[float, ...], steps_by_document: tuple[tuple[float, ...], ...]
) -> float:
    return mix(weights, tuple(prod(steps) for steps in steps_by_document))


def token_likelihood(
    weights: tuple[float, ...], steps_by_document: tuple[tuple[float, ...], ...]
) -> float:
    per_step = zip(*steps_by_document, strict=True)
    return prod(mix(weights, step) for step in per_step)


def main() -> None:
    weights = (0.75, 0.25)
    complete_answer = (0.8, 0.1)
    steps_by_document = ((0.9, 0.2), (0.2, 0.9))
    complete = mix(weights, complete_answer)
    sequence = sequence_likelihood(weights, steps_by_document)
    token = token_likelihood(weights, steps_by_document)

    assert isclose(complete, 0.625)
    assert isclose(sequence, 0.18)
    assert isclose(token, 0.271875)
    assert isclose(mix((0.25, 0.75), complete_answer), 0.275)
    print(f"Complete answer mixture: {complete:.3f}")
    print(f"RAG-Sequence: {sequence:.6f}")
    print(f"RAG-Token: {token:.6f}")


if __name__ == "__main__":
    main()
