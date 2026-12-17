from dataclasses import dataclass

from ch2_5_validating_model_outputs import validate_reply
from ch3_3_inverted_index import Postings, build_index
from ch5_1_rag_definition import QUESTION, fixture_generate
from ch5_3_core_rag_modules import organize, retrieve


@dataclass(frozen=True)
class Snapshot:
    version: str
    corpus: dict[str, str]
    index: Postings
    lengths: dict[str, int]


def build_snapshot(version: str, source: dict[str, str]) -> Snapshot:
    corpus = source.copy()
    index, lengths = build_index(corpus)
    return Snapshot(version, corpus, index, lengths)


def evaluate(snapshot: Snapshot, allowed: set[str]) -> tuple[list[str], str]:
    candidates = retrieve(snapshot.corpus, snapshot.index, snapshot.lengths, QUESTION, allowed, 2)
    prompt, included = organize(QUESTION, candidates, max_chars=160)
    reply = validate_reply(fixture_generate(prompt), set(included))
    assert reply.status == "answered"
    return included, reply.answer


def main() -> None:
    source = {"A-2026": "Depot A weekday dispatch cutoff is 16:00."}
    published = build_snapshot("index-1", source)
    source.clear()
    source["A-2026-R2"] = "Depot A weekday dispatch cutoff is 15:30."

    before_ids, before_answer = evaluate(published, {"A-2026"})
    assert before_ids == ["A-2026"] and "16:00" in before_answer
    print(f"Edited source, published {published.version}: {before_ids} {before_answer}")

    replacement = build_snapshot("index-2", source)
    published = replacement
    after_ids, after_answer = evaluate(published, {"A-2026-R2"})
    assert after_ids == ["A-2026-R2"] and "15:30" in after_answer
    print(f"Refreshed {published.version}: {after_ids} {after_answer}")


if __name__ == "__main__":
    main()
