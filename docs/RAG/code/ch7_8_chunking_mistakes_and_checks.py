from collections.abc import Callable
from dataclasses import dataclass, replace

import tiktoken


@dataclass(frozen=True)
class Span:
    revision: str
    start: int
    end: int
    body: str


def check_chunks(
    source: str,
    revision: str,
    chunks: list[Span],
    protected: tuple[int, int],
    prefix: str,
    limit: int,
    count: Callable[[str], int],
) -> str | None:
    covered_end = 0
    for chunk in sorted(chunks, key=lambda item: item.start):
        if chunk.revision != revision or not 0 <= chunk.start < chunk.end <= len(source):
            return "bad source locator"
        if chunk.body != source[chunk.start:chunk.end]:
            return "excerpt differs from the source"
        if chunk.start > covered_end:
            return "gap in source coverage"
        if count(prefix + chunk.body) > limit:
            return "rendered chunk exceeds the token cap"
        covered_end = max(covered_end, chunk.end)
    if covered_end != len(source):
        return "gap in source coverage"
    begin, end = protected
    if not any(chunk.start <= begin and end <= chunk.end for chunk in chunks):
        return "protected evidence was split"
    return None


def main() -> None:
    source = "Café carrier desk.\n\nDepot A / Weekday\nOrders close at 15:30.\n"
    revision = "handbook-r2"
    boundary = source.index("\n\n") + 2
    protected = (boundary, len(source))
    encoding = tiktoken.get_encoding("cl100k_base")

    def count(text: str) -> int:
        return len(encoding.encode_ordinary(text))

    def section(start: int, end: int) -> Span:
        return Span(revision, start, end, source[start:end])

    fixed = [section(start, min(start + 32, len(source))) for start in range(0, len(source), 32)]
    structured = [section(0, boundary), section(boundary, len(source))]
    prefix = "Alder handbook\n"
    fixed_result = check_chunks(source, revision, fixed, protected, prefix, 24, count)
    good_result = check_chunks(source, revision, structured, protected, prefix, 24, count)
    long_prefix = "Dispatch guide appendix " * 10
    long_result = check_chunks(source, revision, structured, protected, long_prefix, 24, count)

    assert fixed_result == "protected evidence was split"
    assert good_result is None
    assert long_result == "rendered chunk exceeds the token cap"
    stale = [structured[0], replace(structured[1], revision="handbook-r1")]
    assert check_chunks(source, revision, stale, protected, prefix, 24, count) == "bad source locator"
    assert check_chunks(source, revision, structured[1:], protected, prefix, 24, count) == "gap in source coverage"
    print("Blind character windows:", fixed_result)
    print("Structure-aware chunks:", good_result or "accepted")
    print("Large prefix:", long_result)


if __name__ == "__main__":
    main()
