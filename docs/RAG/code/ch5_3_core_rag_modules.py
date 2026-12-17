from ch2_5_validating_model_outputs import validate_reply
from ch3_1_retrieval_problem import CORPUS
from ch3_3_inverted_index import Postings, build_index
from ch3_5_bm25 import bm25
from ch3_7_ranked_retrieval_and_top_k import top_k
from ch5_1_rag_definition import QUESTION, fixture_generate, render_prompt


def retrieve(
    corpus: dict[str, str], index: Postings, lengths: dict[str, int],
    query: str, allowed: set[str], k: int,
) -> list[tuple[str, str]]:
    scores = bm25(index, lengths, query)
    return [(source_id, corpus[source_id]) for source_id, _ in top_k(scores, k, allowed)]


def organize(
    question: str, candidates: list[tuple[str, str]], max_chars: int
) -> tuple[str, list[str]]:
    kept = []
    prompt = render_prompt(question, kept)
    if len(prompt) > max_chars:
        raise ValueError("The question does not fit")
    for candidate in candidates:
        trial = [*kept, candidate]
        trial_prompt = render_prompt(question, trial)
        if len(trial_prompt) <= max_chars:
            kept = trial
            prompt = trial_prompt
    return prompt, [source_id for source_id, _ in kept]


def main() -> None:
    index, lengths = build_index(CORPUS)
    candidates = retrieve(CORPUS, index, lengths, QUESTION, {"A-2026", "CARRIER"}, 2)
    candidate_ids = [source_id for source_id, _ in candidates]
    assert candidate_ids == ["A-2026", "CARRIER"]
    assert retrieve(CORPUS, index, lengths, QUESTION, set(), 2) == []

    enough = len(render_prompt(QUESTION, [("A-2026", CORPUS["A-2026"])]))
    tight = len(render_prompt(QUESTION, []))
    print("Candidate IDs:", candidate_ids)
    for label, limit, expected_ids in [
        ("Policy fits", enough, ["A-2026"]), ("Question only", tight, []),
    ]:
        prompt, sent_ids = organize(QUESTION, candidates, limit)
        reply = validate_reply(fixture_generate(prompt), set(sent_ids))
        assert sent_ids == expected_ids
        assert reply.source_ids == expected_ids
        assert reply.status == ("answered" if expected_ids else "insufficient_evidence")
        print(f"{label}: prompt sources={sent_ids}, status={reply.status}")


if __name__ == "__main__":
    main()
