from math import exp, hypot, log

from ch4_3_similarity_measures import dot


def pair_loss(query: tuple, positive: tuple, negative: tuple, temperature: float):
    positive_logit = dot(query, positive) / temperature
    negative_logit = dot(query, negative) / temperature
    offset = max(positive_logit, negative_logit)
    a = exp(positive_logit - offset)
    b = exp(negative_logit - offset)
    return offset + log(a + b) - positive_logit, b / (a + b)


def gradient_step(
    query: tuple, positive: tuple, negative: tuple, temperature: float, rate: float
) -> tuple[tuple[float, ...], float]:
    _, negative_probability = pair_loss(query, positive, negative, temperature)
    weight = negative_probability / temperature
    gradient = tuple(weight * (n - p) for p, n in zip(positive, negative, strict=True))
    updated = tuple(q - rate * g for q, g in zip(query, gradient, strict=True))
    return updated, hypot(*gradient)


def main() -> None:
    query = (1.0, 0.0)
    weekday = (0.6, 0.8)
    holiday = (0.8, 0.6)
    printer = (-1.0, 0.0)
    temperature = 0.5
    before, _ = pair_loss(query, weekday, holiday, temperature)
    updated, hard_gradient = gradient_step(query, weekday, holiday, temperature, 0.5)
    _, easy_gradient = gradient_step(query, weekday, printer, temperature, 0.5)
    after, _ = pair_loss(updated, weekday, holiday, temperature)

    assert after < before
    assert dot(updated, weekday) - dot(updated, holiday) > dot(query, weekday) - dot(query, holiday)
    assert hard_gradient > easy_gradient
    print(f"Holiday comparison loss: {before:.3f} -> {after:.3f}")
    print(f"Updated query: ({updated[0]:.3f}, {updated[1]:.3f})")
    print(f"Gradient lengths: hard={hard_gradient:.3f}, easy={easy_gradient:.3f}")


if __name__ == "__main__":
    main()
