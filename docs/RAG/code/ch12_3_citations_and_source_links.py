from dataclasses import dataclass

Location = tuple[str, str, int]


@dataclass(frozen=True)
class Source:
    location: Location
    excerpt: str


def resolve_citation(
    label: str, prompt_sources: dict[str, Source],
    allowed: set[Location], quote: str | None = None,
) -> Location:
    source = prompt_sources.get(label)
    if source is None:
        raise ValueError("Unknown source label")
    if source.location not in allowed:
        raise PermissionError("Source is no longer authorized")
    if quote is not None and (not quote or quote not in source.excerpt):
        raise ValueError("Quote does not appear in the supplied excerpt")
    return source.location


if __name__ == "__main__":
    location = ("alder/handbook", "r2", 4)
    body = "Depot A weekday orders close at 15:30."
    prompt_sources = {"S1": Source(location, body)}
    allowed = {location}
    assert resolve_citation("S1", prompt_sources, allowed) == location
    print("Resolved S1:", resolve_citation("S1", prompt_sources, allowed, body))

    failures = [
        ("S9", allowed, None, ValueError),
        ("S1", allowed, "orders close at 16:00", ValueError),
        ("S1", set(), None, PermissionError),
    ]
    for label, accessible, quote, expected in failures:
        try:
            resolve_citation(label, prompt_sources, accessible, quote)
        except expected as error:
            print(f"{label}: {error}")
        else:
            raise AssertionError(f"Expected {expected.__name__}")
