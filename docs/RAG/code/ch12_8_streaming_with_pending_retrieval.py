from collections.abc import Iterator

Outcome = tuple[str, str | None]
Event = tuple[str, str]


def stream_cutoff(outcomes: list[Outcome]) -> Iterator[Event]:
    yield "progress", "Checking handbook and approved exceptions."
    needed = {"base", "exception"}
    resolved = {}
    for branch, result in outcomes:
        if branch == "timeout":
            break
        if branch in needed:
            resolved[branch] = result
            needed.remove(branch)
        if not needed:
            if resolved["base"] is None:
                yield "unavailable", "No verified base policy."
            else:
                cutoff = resolved["exception"] or resolved["base"]
                yield "answer", f"Applicable cutoff: {cutoff}."
            return
    yield "unavailable", "Required policy check did not complete."


if __name__ == "__main__":
    cases = [
        ("Override arrived", [("base", "15:30"), ("exception", "14:00")],
         ("answer", "Applicable cutoff: 14:00.")),
        ("Exception checked first", [("exception", None), ("base", "15:30")],
         ("answer", "Applicable cutoff: 15:30.")),
        ("Exception timed out", [("base", "15:30"), ("base", "15:30"), ("timeout", None)],
         ("unavailable", "Required policy check did not complete.")),
    ]
    for case, outcomes, expected in cases:
        events = list(stream_cutoff(outcomes))
        assert len(events) == 2 and events[0][0] == "progress"
        assert events[-1] == expected
        print(case, events)
