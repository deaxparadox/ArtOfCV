"""Shared Chapter 15 corpus, labelled questions and two retrievers."""
from ch3_2_tokenization_and_normalization import analyze
from ch3_3_inverted_index import build_index
from ch3_5_bm25 import bm25
from ch4_2_from_counts_to_transformers import MiniLMEncoder
from ch10_1_exact_vector_search import exact_top_k

CHUNKS = {
    "E-4021": "E-4021: restart the label printer and check its connection.",
    "E-4022": "E-4022: clear the paper jam in the label printer.",
    "E-4031": "E-4031: replace the empty ribbon in the label printer.",
    "E-5021": "E-5021: recharge the handheld scanner and pair it again.",
    "PX-100": "PX-100 pallet wrap is stocked in aisle 4.",
    "PX-110": "PX-110 pallet wrap is stocked in aisle 9.",
    "PX-100-B": "PX-100B heavy pallet wrap is stocked in aisle 2.",
    "A-weekday": "Depot A weekday orders close at 15:30 for same-day dispatch.",
    "A-holiday": "Depot A published holiday orders close at 13:00.",
    "B-weekday": "Depot B weekday orders close at 17:00 for same-day dispatch.",
    "late": "Orders received after the cutoff leave on the next working day.",
    "carrier": "The carrier collects loaded vans at 17:00.",
    "returns": "Return requests must be filed within 14 days of delivery.",
    "damaged": "Photograph a damaged parcel before opening a claim.",
    "missing": "Report a shipment that never arrived to the claims desk.",
    "address": "A delivery address can be changed until the van is loaded.",
    "forklift": "Only certified staff may operate a forklift.",
    "visitor": "Visitors must sign in at reception and wear a vest.",
}

# question, chunk that answers it, kind, split
QUESTIONS = [
    ("E-4022", "E-4022", "exact", "dev"),
    ("what does E-4031 mean", "E-4031", "exact", "dev"),
    ("where is PX-110", "PX-110", "exact", "dev"),
    ("my box got squashed", "damaged", "paraphrase", "dev"),
    ("how long to send something back", "returns", "paraphrase", "dev"),
    ("who is allowed to drive the lift truck", "forklift", "paraphrase", "dev"),
    ("the parcel never showed up", "missing", "paraphrase", "dev"),
    ("Depot A holiday cutoff", "A-holiday", "mixed", "dev"),
    ("scanner died, error E-5021", "E-5021", "mixed", "dev"),
    ("E-4021", "E-4021", "exact", "test"),
    ("aisle for PX-100B", "PX-100-B", "exact", "test"),
    ("PX-100 location", "PX-100", "exact", "test"),
    ("guests arriving at the warehouse", "visitor", "paraphrase", "test"),
    ("can I send it to a different house", "address", "paraphrase", "test"),
    ("I ordered too late, when will it ship", "late", "paraphrase", "test"),
    ("when do the lorries get picked up", "carrier", "paraphrase", "test"),
    ("Depot B weekday cutoff", "B-weekday", "mixed", "test"),
    ("printer ribbon ran out", "E-4031", "mixed", "test"),
]


# Words that say little about the topic. Chosen by hand for this corpus.
STOP = set("a an the is are was to of in on at for and or i it my me we you "
           "who what when where how do does can will be been with from "
           "after before must".split())


def content(text: str) -> str:
    return " ".join(word for word in analyze(text) if word not in STOP)


class Retrievers:
    def __init__(self, chunks: dict[str, str] = CHUNKS) -> None:
        self.index, self.lengths = build_index(chunks)
        self.encoder = MiniLMEncoder()
        rows = self.encoder.encode(list(chunks.values())).tolist()
        self.vectors = {n: tuple(v) for n, v in zip(chunks, rows, strict=True)}

    def sparse(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        scores = bm25(self.index, self.lengths, query)
        return sorted(scores.items(), key=lambda s: (-s[1], s[0]))[:k]

    def dense(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        vector = tuple(self.encoder.encode([query])[0].tolist())
        return exact_top_k(vector, self.vectors, set(self.vectors), k)
