import json
import os
from pathlib import Path

import tiktoken


RULE = "Answer from the supplied evidence and cite its labels."
QUESTION = "What are the weekday and published holiday cutoffs for Depot A?"


def render(evidence: list[dict[str, str]]) -> str:
    records = json.dumps(evidence, ensure_ascii=False, separators=(",", ":"))
    return f"{RULE}\nEvidence: {records}\nQuestion: {QUESTION}"


def pack(
    ranked: list[tuple[str, str]], encoding: tiktoken.Encoding, limit: int,
) -> tuple[str, list[dict[str, str]]]:
    accepted: list[dict[str, str]] = []
    if len(encoding.encode_ordinary(render(accepted))) > limit:
        raise ValueError("The instructions and question exceed the input budget")
    for source, body in ranked:
        record = {"label": f"S{len(accepted) + 1}", "source": source, "text": body}
        proposed = [*accepted, record]
        if len(encoding.encode_ordinary(render(proposed))) <= limit:
            accepted = proposed
    return render(accepted), accepted


if __name__ == "__main__":
    os.environ.setdefault(
        "TIKTOKEN_CACHE_DIR", str(Path(__file__).parent / ".venv" / "tokenizer-cache")
    )
    encoding = tiktoken.get_encoding("o200k_base")
    ranked = [
        ("r2/page-4", "Depot A weekday orders close at 15:30."),
        ("r2/page-5", "On published holidays, Depot A orders close at 13:00."),
        ("carrier/page-1", "The carrier collects at 17:00. " * 20),
    ]
    for limit, expected in ((150 - 35, 2), (65, 1)):
        prompt, kept = pack(ranked, encoding, limit)
        spent = len(encoding.encode_ordinary(prompt))
        assert len(kept) == expected and spent <= limit
        refs = [(row["label"], row["source"]) for row in kept]
        print(f"Input {spent}/{limit} tokens: {refs}")
