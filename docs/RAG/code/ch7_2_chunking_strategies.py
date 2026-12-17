from collections.abc import Callable

import tiktoken


def render(heading: str, units: list[str]) -> str:
    return heading + "\n" + " ".join(units)


def pack_section(
    heading: str, sentences: list[str], limit: int, count: Callable[[str], int]
) -> list[str]:
    chunks = []
    pending = []
    for sentence in sentences:
        if count(render(heading, [sentence])) > limit:
            raise ValueError("One sentence and its heading exceed the token budget")
        candidate = [*pending, sentence]
        if pending and count(render(heading, candidate)) > limit:
            chunks.append(render(heading, pending))
            pending = [sentence]
        else:
            pending = candidate
    if pending:
        chunks.append(render(heading, pending))
    return chunks


def main() -> None:
    encoding = tiktoken.get_encoding("cl100k_base")

    def count(text: str) -> int:
        return len(encoding.encode_ordinary(text))

    weekday = [
        "Orders received before 15:30 qualify for same-day dispatch.",
        "Use the intake time in the depot's time zone.",
        "Check any signed route exceptions separately.",
    ]
    chunks = pack_section("Depot A / Weekday", weekday, 28, count)
    chunks += pack_section("Depot A / Holiday", ["The holiday cutoff is 13:00."], 28, count)
    assert [count(chunk) for chunk in chunks] == [20, 25, 15]
    assert pack_section("Depot A / Weekday", [], 28, count) == []
    print("Trial weekday first pair:", count(render("Depot A / Weekday", weekday[:2])))
    for chunk in chunks:
        heading, _, body = chunk.partition("\n")
        print(f"{count(chunk)} tokens: {heading} | {body}")

    try:
        pack_section("Depot A / Weekday", weekday, 19, count)
    except ValueError as error:
        print("Oversized sentence:", error)
    else:
        raise AssertionError("An oversized sentence should not be silently cut")


if __name__ == "__main__":
    main()
