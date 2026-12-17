from dataclasses import dataclass


@dataclass
class Clock:
    now: int = 0

    def spend(self, cost: int, deadline: int) -> bool:
        finish = self.now + cost
        self.now = min(finish, deadline)
        return finish <= deadline


def retrieve(
    search_ms: int, has_hit: bool, fallback_ms: int,
    fallback_has_evidence: bool, expansion_ms: int = 20,
) -> tuple[str, int]:
    clock = Clock()
    deadline = 100
    primary = deadline - 15

    if (
        clock.spend(10, primary)
        and clock.spend(25, primary)
        and clock.spend(search_ms, primary)
    ):
        if not has_hit:
            return "no match", clock.now
        if clock.spend(expansion_ms, primary):
            return "dense evidence", clock.now

    if clock.spend(fallback_ms, deadline) and fallback_has_evidence:
        return "lexical evidence", clock.now
    return "unavailable", clock.now


if __name__ == "__main__":
    cases = [
        ("Normal", (30, True, 12, True), ("dense evidence", 85)),
        ("Completed empty", (30, False, 12, True), ("no match", 65)),
        ("Slow search", (100, True, 12, True), ("lexical evidence", 97)),
        ("Slow expansion", (40, True, 12, True), ("lexical evidence", 97)),
        ("Both paths late", (100, True, 18, True), ("unavailable", 100)),
        ("Insufficient fallback", (100, True, 12, False), ("unavailable", 97)),
    ]
    for label, arguments, expected in cases:
        status, elapsed = retrieve(*arguments)
        assert (status, elapsed) == expected
        print(f"{label}: {status} at {elapsed} ms")
