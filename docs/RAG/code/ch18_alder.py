"""Shared Chapter 18 corpus: three policies whose chunks never say whose they are."""
from ch15_alder import Retrievers, content

DOCUMENTS = {
    "alder25": ("Alder Logistics dispatch policy, financial year 2025", {
        "weekday": "Orders placed before 14:00 leave the same day.",
        "holiday": "On published holidays the order desk closes at 11:00.",
        "returns": "Goods can be sent back within 14 days of delivery.",
        "damage": "Report damaged goods within 24 hours.",
    }),
    "alder26": ("Alder Logistics dispatch policy, financial year 2026", {
        "weekday": "Orders placed before 15:30 leave the same day.",
        "holiday": "On published holidays the order desk closes at 13:00.",
        "returns": "Goods can be sent back within 30 days of delivery.",
        "damage": "Report damaged goods within 48 hours.",
    }),
    "birch26": ("Birch Freight dispatch policy, financial year 2026", {
        "weekday": "Orders placed before 17:00 leave the same day.",
        "holiday": "On published holidays the order desk closes at 12:00.",
        "returns": "Goods can be sent back within 21 days of delivery.",
        "damage": "Report damaged goods within 72 hours.",
    }),
}
CHUNKS = {f"{doc}/{part}": text
          for doc, (_, parts) in DOCUMENTS.items()
          for part, text in parts.items()}

_ASK = {
    "weekday": "What is the same-day order cutoff at {company} for {year}?",
    "holiday": "When does the {company} order desk close on holidays in {year}?",
    "returns": "How many days do {company} customers have to return goods in {year}?",
    "damage": "How quickly must damage be reported to {company} in {year}?",
}
_WHO = {"alder25": ("Alder", "2025"), "alder26": ("Alder", "2026"),
        "birch26": ("Birch", "2026")}
QUESTIONS = [
    (_ASK[part].format(company=company, year=year), f"{doc}/{part}")
    for doc, (company, year) in _WHO.items() for part in _ASK
]


def searchers(texts: dict[str, str]):
    """Dense, keyword and fused search over one set of indexed texts."""
    from ch15_4_rank_and_score_fusion import rrf

    plain = Retrievers(texts)
    words = Retrievers({n: content(t) for n, t in texts.items()})

    def dense(q: str) -> list[str]:
        return [n for n, _ in plain.dense(q, len(texts))]

    def keyword(q: str) -> list[str]:
        return [n for n, _ in words.sparse(content(q), len(texts))]

    def hybrid(q: str) -> list[str]:
        return [n for n, _ in rrf(words.sparse(content(q), len(texts)),
                                  plain.dense(q, len(texts)))]

    return {"dense": dense, "bm25": keyword, "hybrid": hybrid}


def recall_at(search, k: int) -> int:
    """Questions whose needed chunk is among the first k results."""
    return sum(gold in search(q)[:k] for q, gold in QUESTIONS)


def title_context() -> dict[str, str]:
    """Prefix every chunk with its document's title."""
    return {f"{doc}/{part}": f"{title}. {text}"
            for doc, (title, parts) in DOCUMENTS.items()
            for part, text in parts.items()}
