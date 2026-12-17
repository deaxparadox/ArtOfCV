from dataclasses import dataclass

from ch3_3_inverted_index import build_index
from ch3_5_bm25 import bm25
from ch3_7_ranked_retrieval_and_top_k import top_k


@dataclass(frozen=True)
class Passage:
    chunk_id: str
    section_path: tuple[str, ...]
    body: str

    def with_scope(self) -> str:
        return " / ".join(self.section_path) + "\n" + self.body


def rank(corpus: dict[str, str], query: str) -> list[tuple[str, float]]:
    index, lengths = build_index(corpus)
    return top_k(bm25(index, lengths, query), len(corpus))


def main() -> None:
    passages = [
        Passage("00-birch", ("Dispatch handbook", "Birch", "FY2026 Q4", "Depot B"),
                "Weekday dispatch cutoff is 13:00."),
        Passage("10-alder", ("Dispatch handbook", "Alder", "FY2026 Q4", "Depot A"),
                "Weekday dispatch cutoff is 15:30."),
    ]
    query = "Alder Q4 weekday dispatch cutoff"
    bodies = {passage.chunk_id: passage.body for passage in passages}
    with_headings = {passage.chunk_id: passage.with_scope() for passage in passages}
    raw = rank(bodies, query)
    scoped = rank(with_headings, query)

    assert raw[0][1] == raw[1][1]
    assert raw[0][0] == "00-birch" and scoped[0][0] == "10-alder"
    assert scoped[0][1] > scoped[1][1]
    print("Body-only rank:", [chunk_id for chunk_id, _ in raw])
    print("Scope-aware rank:", [chunk_id for chunk_id, _ in scoped])
    print("Evidence for generation:")
    print(with_headings[scoped[0][0]])


if __name__ == "__main__":
    main()
