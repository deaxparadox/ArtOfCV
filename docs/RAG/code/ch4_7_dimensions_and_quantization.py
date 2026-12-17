from ch4_3_similarity_measures import cosine, dot


def quantize(vector: tuple[float, ...], step: float) -> tuple[int, ...]:
    if step <= 0:
        raise ValueError("Quantization step must be positive")
    return tuple(max(-127, min(127, round(value / step))) for value in vector)


def dequantize(codes: tuple[int, ...], step: float) -> tuple[float, ...]:
    return tuple(code * step for code in codes)


def main() -> None:
    query = (1.0, 0.0, 1.0)
    weekday = (0.7, 0.2, 1.0)
    holiday = (1.0, 0.0, 0.0)
    full = (cosine(query, weekday), cosine(query, holiday))
    prefix = (cosine(query[:2], weekday[:2]), cosine(query[:2], holiday[:2]))
    assert full[0] > full[1]
    assert prefix[0] < prefix[1]

    step = 0.01
    first, second = (0.502, 0.0), (0.501, 0.0)
    first_codes = quantize(first, step)
    second_codes = quantize(second, step)
    assert dot((1.0, 0.0), first) > dot((1.0, 0.0), second)
    assert first_codes == second_codes == (50, 0)
    assert dequantize(first_codes, step) == (0.5, 0.0)
    assert quantize((-3.0, 3.0), step) == (-127, 127)

    print(f"Full cosine: weekday={full[0]:.3f}, holiday={full[1]:.3f}")
    print(f"Prefix cosine: weekday={prefix[0]:.3f}, holiday={prefix[1]:.3f}")
    print(f"Quantized codes: {first_codes} and {second_codes}")


if __name__ == "__main__":
    main()
