import pymupdf

from ch3_3_inverted_index import build_index
from ch3_5_bm25 import bm25
from ch3_7_ranked_retrieval_and_top_k import top_k
from ch6_3_document_parsing import add_handbook_pages, read_grid


GOLD_ID = "A-WEEKDAY"
GOLD_TEXT = "Depot A weekday dispatch cutoff is 15:30."
QUESTION = "Depot A weekday dispatch cutoff"


def render_rows(rows: list[tuple[str, ...]]) -> dict[str, str]:
    return {
        f"A-{day.upper()}": f"{depot} {day.lower()} dispatch cutoff is {cutoff}."
        for depot, day, cutoff in rows[1:]
    }


def search(corpus: dict[str, str], depth: int) -> list[tuple[str, str]]:
    index, lengths = build_index(corpus)
    ranked = top_k(bm25(index, lengths, QUESTION), depth)
    return [(source_id, corpus[source_id]) for source_id, _ in ranked]


def check(hits: list[tuple[str, str]]) -> tuple[bool, bool]:
    id_hit = any(source_id == GOLD_ID for source_id, _ in hits)
    evidence_hit = (GOLD_ID, GOLD_TEXT) in hits
    return id_hit, evidence_hit


def main() -> None:
    with pymupdf.open() as handbook:
        add_handbook_pages(handbook)
        complete = render_rows(read_grid(handbook[1]))

    lossy = {**complete, GOLD_ID: complete[GOLD_ID].replace(" weekday", "", 1)}
    assert check(search(lossy, 1)) == (True, False)
    assert check(search(lossy, 2)) == (True, False)
    assert check(search(complete, 1)) == (True, True)
    for label, corpus in [("Lost scope", lossy), ("Preserved scope", complete)]:
        hits = search(corpus, 1)
        id_hit, evidence_hit = check(hits)
        print(f"{label}: {hits[0][0]}, ID hit={id_hit}, evidence hit={evidence_hit}")
        print(f"  {hits[0][1]}")


if __name__ == "__main__":
    main()
