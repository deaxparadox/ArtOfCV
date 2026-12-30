"""Shared Chapter 14 corpus and search helper (Sections 14.1-14.10)."""
from ch4_2_from_counts_to_transformers import MiniLMEncoder
from ch10_1_exact_vector_search import exact_top_k

CHUNKS = {
    "A-weekday": "Depot A weekday orders close at 15:30 for same-day dispatch.",
    "A-holiday": "Depot A published holiday orders close at 13:00.",
    "B-weekday": "Depot B weekday orders close at 17:00 for same-day dispatch.",
    "B-holiday": "Depot B does not dispatch on published holidays.",
    "route-bay3": "Orders from Bay 3 are processed by Depot A.",
    "route-bay7": "Orders from Bay 7 are processed by Depot B.",
    "carrier": "The carrier collects loaded vans at 17:00.",
    "late": "Orders received after the cutoff leave on the next working day.",
    "returns": "Return requests must be filed within 14 days of delivery.",
    "damaged": "Photograph a damaged parcel before opening a claim.",
    "E-4021": "E-4021: restart the label printer and check its connection.",
    "E-4022": "E-4022: clear the paper jam in the label printer.",
}


class Search:
    def __init__(self, chunks: dict[str, str] = CHUNKS) -> None:
        self.encoder = MiniLMEncoder()
        vectors = self.encoder.encode(list(chunks.values())).tolist()
        self.index = {name: tuple(v) for name, v in zip(chunks, vectors, strict=True)}

    def __call__(self, query: str, k: int = 3) -> list[tuple[str, float]]:
        vector = tuple(self.encoder.encode([query])[0].tolist())
        return exact_top_k(vector, self.index, set(self.index), k)
