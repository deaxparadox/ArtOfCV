import os
from pathlib import Path

import tiktoken


RULES = (
    "Answer using authorized excerpts. Cite each supported claim. "
    "If a required rule is missing, identify the evidence gap. "
    "Return an answer with its source labels.\n"
)


def shared_prefix(left: list[int], right: list[int]) -> int:
    for position, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return position
    return min(len(left), len(right))


if __name__ == "__main__":
    os.environ.setdefault(
        "TIKTOKEN_CACHE_DIR", str(Path(__file__).parent / ".venv" / "tokenizer-cache")
    )
    encoding = tiktoken.get_encoding("o200k_base")
    a = "Evidence S1: Depot A weekday cutoff is 15:30.\nQuestion: Which time applies?"
    b = "Evidence S1: Depot B weekday cutoff is 17:00.\nQuestion: Which time applies?"
    a_trace = "Trace: zebra\n"
    b_trace = "Trace: orchid\n"
    assert shared_prefix([], [1]) == 0
    assert shared_prefix([1, 2], [1, 2, 3]) == 2

    layouts = [
        ("Rules first", RULES + a + "\n" + a_trace, RULES + b + "\n" + b_trace),
        ("Trace first", a_trace + RULES + a, b_trace + RULES + b),
    ]
    lengths = []
    for label, left, right in layouts:
        assert RULES in left and RULES in right and a in left and b in right
        overlap = shared_prefix(encoding.encode_ordinary(left), encoding.encode_ordinary(right))
        lengths.append(overlap)
        print(f"{label}: {overlap} shared prefix tokens")
    assert lengths[0] > lengths[1]
