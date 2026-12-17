from collections.abc import Callable

import tiktoken

from ch3_3_inverted_index import build_index
from ch3_5_bm25 import bm25
from ch3_7_ranked_retrieval_and_top_k import top_k
from ch7_3_chunk_size_and_overlap import covers, windows


type Span = tuple[int, int]


def select(
    units: list[str], spans: list[Span], query: str, limit: int, count: Callable[[str], int]
) -> tuple[list[Span], list[Span], int]:
    offsets = {f"{start}:{end}": (start, end) for start, end in spans}
    corpus = {key: " ".join(units[start:end]) for key, (start, end) in offsets.items()}
    index, lengths = build_index(corpus)
    ranked = [key for key, _ in top_k(bm25(index, lengths, query), 2)]

    packed_ids = []
    packed_text = ""
    for key in ranked:
        trial = f"{packed_text}\n{corpus[key]}" if packed_ids else corpus[key]
        if count(trial) <= limit:
            packed_ids.append(key)
            packed_text = trial
    return [offsets[key] for key in ranked], [offsets[key] for key in packed_ids], count(packed_text)


def positions(spans: list[Span]) -> set[int]:
    return {position for start, end in spans for position in range(start, end)}


def main() -> None:
    units = "Carrier staff confirm loading Depot A weekday cutoff 15:30 local time".split()
    gold = (4, 9)
    relevant = positions([gold])
    query = "Depot A weekday cutoff"
    encoding = tiktoken.get_encoding("cl100k_base")

    def count(text: str) -> int:
        return len(encoding.encode_ordinary(text))

    configurations = [
        ("Fixed", windows(len(units), 6, 0), (0.4, False, 6)),
        ("Overlap", windows(len(units), 6, 2), (1.0, True, 10)),
        ("Sections", [(0, 4), (4, len(units))], (1.0, True, 11)),
    ]
    for name, spans, expected in configurations:
        ranked, packed, tokens = select(units, spans, query, 12, count)
        retrieved = len(positions(ranked) & relevant) / len(relevant)
        delivered = len(positions(packed) & relevant) / len(relevant)
        full_span = any(covers(span, gold) for span in packed)
        repeated = sum(end - start for start, end in ranked) - len(positions(ranked))
        assert retrieved == 1.0
        assert (delivered, full_span, tokens) == expected
        print(f"{name}: retrieval={retrieved:.1f}, packed={delivered:.1f}, complete={full_span}, "
              f"tokens={tokens}, repeated retrieved words={repeated}")

    copies = [(0, 1), (1, 2)]
    ranked, packed, _ = select(["cutoff", "cutoff"], copies, "cutoff", count("cutoff"), count)
    assert ranked == copies and packed == [copies[0]]


if __name__ == "__main__":
    main()
