import tiktoken


RULES = "Answer from the supplied policy. Cite the source ID."
QUESTION = "Can Depot A ship an order received at 16:05 on a weekday?"
REQUIRED = "[A-2026] Depot A weekday dispatch cutoff: 16:00."
BOOKING = "[X-2026] " + (
    "The booking process includes route selection and carrier confirmation. " * 8
)
CARRIER = "[C-2026] Carrier desk closes at 17:00."


def render(passages: list[str]) -> str:
    return "\n".join([f"Rules: {RULES}", f"Question: {QUESTION}", "Evidence:", *passages])


def count_input(encoding: tiktoken.Encoding, passages: list[str]) -> int:
    return len(encoding.encode_ordinary(render(passages)))


def pack(
    encoding: tiktoken.Encoding, budget: int, required: str, optional: list[str]
) -> tuple[list[str], list[int]]:
    selected = [required]
    counts = [count_input(encoding, selected)]
    if counts[0] > budget:
        raise ValueError("Required policy does not fit")
    for passage in optional:
        candidate = [*selected, passage]
        size = count_input(encoding, candidate)
        counts.append(size)
        if size <= budget:
            selected = candidate
    return selected, counts


def main() -> None:
    encoding = tiktoken.get_encoding("cl100k_base")
    window, input_ceiling, output_ceiling, output_reserve = 100, 85, 40, 30
    assert 0 < output_reserve <= output_ceiling
    budget = min(input_ceiling, window - output_reserve)
    selected, counts = pack(encoding, budget, REQUIRED, [BOOKING, CARRIER])
    assert selected == [REQUIRED, CARRIER]
    assert counts == [50, 136, 64]
    print("Input budget:", budget)
    print("Attempted request sizes:", counts)
    print("Final input tokens:", count_input(encoding, selected))

    try:
        pack(encoding, 49, REQUIRED, [])
    except ValueError as error:
        print("Rejected:", error)
    else:
        raise AssertionError("Required policy exceeds the 49-token budget")


if __name__ == "__main__":
    main()
