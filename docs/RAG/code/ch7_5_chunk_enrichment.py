from ch3_3_inverted_index import build_index
from ch3_5_bm25 import bm25
from ch3_7_ranked_retrieval_and_top_k import top_k
from ch7_4_lost_chunk_context import Passage


def searchable_text(passage: Passage, context: str = "") -> str:
    source = passage.with_scope()
    return f"{context}\n{source}" if context else source


def search(text_by_id: dict[str, str], query: str) -> list[str]:
    index, lengths = build_index(text_by_id)
    return [chunk_id for chunk_id, _ in top_k(bm25(index, lengths, query), 2)]


def main() -> None:
    weekday = Passage(
        "A-weekday", ("Alder", "Depot A", "Weekday dispatch"),
        "Orders received before 15:30 qualify for same-day dispatch.",
    )
    carrier = Passage("carrier", ("Alder", "Carrier desk"), "Carrier pickup ends at 17:00.")
    passages = {record.chunk_id: record for record in (weekday, carrier)}
    plain = {chunk_id: searchable_text(passage) for chunk_id, passage in passages.items()}
    enriched = {
        **plain,
        weekday.chunk_id: searchable_text(
            weekday, "Intake deadline for Depot A weekday dispatch orders."
        ),
    }

    before = search(plain, "intake deadline")
    after = search(enriched, "intake deadline")
    assert before == [] and after == ["A-weekday"]
    evidence = passages[after[0]].with_scope()
    incorrect_index_text = searchable_text(weekday, "Intake deadline: 18:00.")
    assert "18:00" in incorrect_index_text and "18:00" not in evidence
    assert "15:30" in evidence
    print("Before enrichment:", before)
    print("After enrichment:", after)
    print("Evidence for generation:")
    print(evidence)


if __name__ == "__main__":
    main()
