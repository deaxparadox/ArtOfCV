from ch4_2_from_counts_to_transformers import MiniLMEncoder


def main() -> None:
    pairs = [
        (
            "Negation",
            "Depot A orders can ship after 16:00.",
            "Depot A orders cannot ship after 16:00.",
        ),
        (
            "Cutoff number",
            "Depot A weekday dispatch cutoff is 16:00.",
            "Depot A weekday dispatch cutoff is 16:30.",
        ),
        (
            "Error identifier",
            "E-4021: label printer offline.",
            "E-4022: label printer offline.",
        ),
        (
            "Unrelated",
            "Depot A orders can ship after 16:00.",
            "Power-cycle the label printer after a jam.",
        ),
    ]
    texts = [text for _, left, right in pairs for text in (left, right)]
    vectors = MiniLMEncoder().encode(texts)
    scores = []
    for pair_index, (label, _, _) in enumerate(pairs):
        i = 2 * pair_index
        score = float(vectors[i] @ vectors[i + 1])
        scores.append(score)
        print(f"{label}: {score:.3f}")

    assert all(score > scores[-1] for score in scores[:-1])
    assert all(score < 1.0 for score in scores[:-1])


if __name__ == "__main__":
    main()
