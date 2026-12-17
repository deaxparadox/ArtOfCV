CORPUS = {
    "A-2025": "Depot A weekday dispatch cutoff is 18:00. Superseded.",
    "A-2026": "Depot A weekday dispatch cutoff is 16:00.",
    "A-HOL": "Depot A holiday dispatch cutoff is 13:00.",
    "B-2026": "Depot B weekday dispatch cutoff is 17:00.",
    "CARRIER": "Carrier dispatch pickup is at 17:00.",
    "PRINT-4021": "E-4021: label printer offline. Clear the print queue and reconnect.",
    "PRINT-4021-CHECK": "If E-4021 stays after reconnecting, check the printer power.",
    "PRINT-4022": "E-4022: label printer paper jam. Clear the jam and reload paper.",
}


def literal_hits(query: str, corpus: dict[str, str]) -> list[str]:
    needle = query.strip().casefold()
    if not needle:
        return []
    return [doc_id for doc_id, text in corpus.items() if needle in text.casefold()]


def main() -> None:
    current_weekday_relevant = {"A-2026"}
    short = literal_hits("Depot A weekday dispatch cutoff", CORPUS)
    paraphrase = literal_hits("When is the last pickup at Depot A on a weekday?", CORPUS)
    supported = [doc_id for doc_id in short if doc_id in current_weekday_relevant]

    assert short == ["A-2025", "A-2026"]
    assert paraphrase == []
    assert supported == ["A-2026"]
    assert literal_hits(" ", CORPUS) == []
    print("Literal shortlist:", short)
    print("Relevant hits:", supported)
    print("Paraphrase hits:", paraphrase)


if __name__ == "__main__":
    main()
