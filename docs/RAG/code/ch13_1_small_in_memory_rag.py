import json

from ch3_3_inverted_index import build_index
from ch3_5_bm25 import bm25
from ch3_7_ranked_retrieval_and_top_k import top_k


DOCUMENTS = {
    "handbook-r2-p4": "Depot A weekday dispatch cutoff is 15:30.",
    "handbook-r2-p5": "Depot A published holiday cutoff is 13:00.",
    "carrier-p1": "The carrier collects Depot A vans at 17:00.",
}


def generate_fixture(prompt: str) -> str:
    evidence = json.loads(prompt)["evidence"]
    if not evidence:
        return "Insufficient evidence."
    row = evidence[0]
    return f"{row['text']} [{row['source']}]"


if __name__ == "__main__":
    postings, lengths = build_index(DOCUMENTS)
    for question, expected in (
        ("Depot A weekday dispatch cutoff", "handbook-r2-p4"),
        ("customs surcharge", None),
    ):
        ranked = top_k(bm25(postings, lengths, question), 1)
        evidence = [{"source": name, "text": DOCUMENTS[name]} for name, _ in ranked]
        assert [row["source"] for row in evidence] == ([expected] if expected else [])
        prompt = json.dumps({
            "instruction": "Answer using only supplied evidence.",
            "question": question,
            "evidence": evidence,
        })
        print("Prompt:", prompt)
        print("Answer:", generate_fixture(prompt))
