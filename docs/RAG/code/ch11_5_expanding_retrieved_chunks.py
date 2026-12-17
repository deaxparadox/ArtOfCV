from dataclasses import dataclass

Lineage = tuple[str, str, str, str]


@dataclass(frozen=True)
class Block:
    name: str
    lineage: Lineage
    ordinal: int
    text: str

    @property
    def words(self) -> int:
        return len(self.text.split())


def expand(
    anchor: Block, blocks: list[Block], allowed: set[str], budget: int,
) -> list[Block]:
    if anchor.name not in allowed or anchor.words > budget:
        return []
    chosen = [anchor]
    remaining = budget - anchor.words
    neighbours = [
        block for block in blocks
        if block.lineage == anchor.lineage and block.name in allowed
        and abs(block.ordinal - anchor.ordinal) == 1
    ]
    for block in sorted(neighbours, key=lambda row: (row.ordinal, row.name)):
        if block.words <= remaining:
            chosen.append(block)
            remaining -= block.words
    return sorted(chosen, key=lambda row: row.ordinal)


if __name__ == "__main__":
    section = ("alder", "handbook", "r2", "depot-a-holiday")
    rule = Block("rule", section, 2, "Orders close at 13:00.")
    blocks = [
        rule,
        Block("scope", section, 1, "Depot A published holidays only."),
        Block("supervisor", section, 3, "Supervisor note."),
        Block("old-scope", ("alder", "handbook", "r1", "depot-a-holiday"),
              1, "Old scope."),
        Block("depot-b", ("alder", "handbook", "r2", "depot-b-holiday"),
              3, "Depot B rules."),
    ]
    allowed = {"rule", "scope", "old-scope", "depot-b"}
    for budget, expected in ((9, ["scope", "rule"]), (4, ["rule"]), (3, [])):
        evidence = expand(rule, blocks, allowed, budget)
        assert [row.name for row in evidence] == expected
        print(f"{budget} words:", [row.text for row in evidence])
    assert expand(rule, blocks, allowed - {"rule"}, 9) == []
