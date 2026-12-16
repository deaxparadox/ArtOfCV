from math import exp, isclose


def probabilities(logits: dict[str, float], temperature: float) -> dict[str, float]:
    if temperature <= 0:
        raise ValueError("Sampling temperature must be positive")
    highest = max(logits.values())
    weights = {
        token: exp((score - highest) / temperature)
        for token, score in logits.items()
    }
    total = sum(weights.values())
    return {token: weight / total for token, weight in weights.items()}


def nucleus(distribution: dict[str, float], p: float) -> dict[str, float]:
    if not 0 < p <= 1:
        raise ValueError("p must be in (0, 1]")
    ranked = sorted(distribution.items(), key=lambda item: item[1], reverse=True)
    kept = {}
    mass = 0.0
    for token, probability in ranked:
        kept[token] = probability
        mass += probability
        if mass >= p:
            break
    return {token: probability / mass for token, probability in kept.items()}


def main() -> None:
    logits = {"16": 2.0, "18": 1.5, "17": 0.7}
    warm = probabilities(logits, 1.0)
    cold = probabilities(logits, 0.25)
    for label, distribution in [("Warm", warm), ("Cold", cold)]:
        kept = nucleus(distribution, 0.80)
        print(label, {token: round(value, 3) for token, value in distribution.items()})
        print("  top-p:", {token: round(value, 3) for token, value in kept.items()})
        assert isclose(sum(kept.values()), 1.0)
    assert list(nucleus(warm, 0.80)) == ["16", "18"]
    assert nucleus(cold, 0.80) == {"16": 1.0}
    assert nucleus(warm, 0.50) == {"16": 1.0}


if __name__ == "__main__":
    main()
