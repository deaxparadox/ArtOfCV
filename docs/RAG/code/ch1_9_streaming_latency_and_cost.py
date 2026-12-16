def collect_stream(events: list[tuple[int, str, str]]) -> tuple[str, int | None, int | None]:
    first_text_ms = None
    pieces = []
    for elapsed_ms, kind, text in events:
        if kind == "delta" and text:
            if first_text_ms is None:
                first_text_ms = elapsed_ms
            pieces.append(text)
        elif kind == "completed":
            return "".join(pieces), first_text_ms, elapsed_ms
    return "".join(pieces), first_text_ms, None


def main() -> None:
    events = [
        (250, "status", "Checking the handbook"),
        (760, "delta", ""),
        (780, "delta", "Depot A"),
        (1420, "delta", " has a weekday cutoff of 16:00."),
        (1820, "completed", ""),
    ]
    answer, first_ms, end_ms = collect_stream(events)
    partial, partial_first_ms, partial_end_ms = collect_stream(events[:3])
    assert (first_ms, end_ms) == (780, 1820)
    assert (partial, partial_first_ms, partial_end_ms) == ("Depot A", 780, None)
    assert collect_stream([(12, "completed", "")]) == ("", None, 12)
    print(answer)
    print(f"First text: {first_ms} ms, complete: {end_ms} ms")
    print(f"Interrupted stream: {partial!r}, complete: {partial_end_ms is not None}")


if __name__ == "__main__":
    main()
