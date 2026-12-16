from decimal import Decimal


def estimate_cost(input_tokens: int, cached_tokens: int, output_tokens: int) -> Decimal:
    if not 0 <= cached_tokens <= input_tokens or output_tokens < 0:
        raise ValueError("Invalid token counts")

    ordinary_tokens = input_tokens - cached_tokens
    ordinary_charge = ordinary_tokens * Decimal("2.00")
    cached_charge = cached_tokens * Decimal("0.50")
    output_charge = output_tokens * Decimal("8.00")
    return (ordinary_charge + cached_charge + output_charge) / 1_000_000


def main() -> None:
    cold = estimate_cost(2400, 0, 180)
    warm = estimate_cost(2400, 1800, 180)
    assert cold == Decimal("0.00624")
    assert warm == Decimal("0.00354")
    assert cold - warm == Decimal("0.00270")
    assert estimate_cost(100, 100, 0) == Decimal("0.00005")
    print(f"No reuse: ${cold:.5f}")
    print(f"1800 cached input tokens: ${warm:.5f}")
    print(f"Difference: ${cold - warm:.5f}")


if __name__ == "__main__":
    main()
