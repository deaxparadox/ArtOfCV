# 5.2 How several passages can contribute to an answer probability

Alder’s retriever returns the current weekday policy and an older copy. In [Section 5.1](QA-5.1-rag-definition.md) the application picked a record and supplied it as input. The original RAG research paper explores another coupling. It assigns weights to candidate passages and combines what the generator predicts with each one. This changes what the model can learn from an answer during training.

## Follow each route to the same output

Let `x` be the question, `d` a candidate document, and `y` a particular complete answer sequence. The **conditional probability** `P(d | x)` is the modeled weight of choosing document `d` given the question. The value `P(y | x, d)` is the generator’s probability of producing that answer sequence when conditioned on the question and that document. A similarity or BM25 score from Chapter 4 or [Section 3.5](QA-3.5-bm25.md) is generally a ranking score. It does not become a probability simply because it is written in this equation.

Imagine a model that first chooses a single document internally, then generates with that document. The user sees the answer and the choice of document can remain hidden. That hidden choice is a **latent variable**. The probability of choosing the current policy and obtaining a particular answer is the probability of choosing it times the probability of the answer given that choice. The older policy is another route to the same output. Only one document is selected in each route, so the routes are disjoint and their probabilities add. This is the **law of total probability**. Summing over the unknown choice is called **marginalization**.

```text
P(y | x) = sum over d of P(d | x) * P(y | x, d)
```

Take two illustrative weights, 0.75 for the current policy and 0.25 for the older copy. Suppose the chance of the complete answer “16:00” is 0.8 given the current policy and 0.1 given the older copy. The current route contributes 0.60 and the older one contributes 0.025. The total is 0.625. One high conditional score cannot contribute much if its document has little probability mass. In a large corpus, practical implementations often approximate the sum with the highest-scoring documents instead of evaluating the generator on every source. When a small example normalizes weights over a retained shortlist, the resulting distribution is explicitly for that shortlist.

## Move the sum and see what changes

The original paper calls the one-document-per-answer formulation **RAG-Sequence**. From [Section 1.1](QA-1.1-next-token-prediction.md), a sequence is generated one step at a time. Its probability under a fixed document is the product of those step probabilities, each conditioned on the prefix that came before. RAG-Sequence first takes that product for each document, then takes the weighted sum. **RAG-Token** moves the weighted sum inside the product. Each generation step gets a mixture over the retained documents, so different documents can contribute differently at each step. The original variant retrieves a candidate set using the input question. Token-level mixing can reuse that set across steps without a fresh search for every token.

Consider an answer with two illustrative generation steps. Use the same retrieval weights as above. For the current document, the model gives probabilities 0.9 and 0.2 to the two requested steps. For the second document it gives 0.2 and 0.9. The second step probabilities here are already conditioned on the first step of the chosen answer, using the candidate document for that term. Each document’s sequence product is 0.18, so the sequence mixture also gives 0.18. At the first step, weighting the two candidates gives 0.725. At the second it gives 0.375. Multiplying gives 0.271875. One formulation rewards a single passage for supporting the full sequence. The other allows strong support at different steps to contribute across passages. Neither calculation establishes factual correctness or tells the user which citation to trust.

Use Python 3.13. `mix` walks the weights and conditional likelihoods together, multiplies each pair, and adds the contributions. `sequence_likelihood` calls `prod` to get one complete likelihood per document. `token_likelihood` uses `zip(*steps_by_document, strict=True)` to gather the per-document probabilities for the same step before mixing, then multiplies the resulting step probabilities. All numerical values are invented for the example.

Run [`ch5_2_probabilistic_rag.py`](code/ch5_2_probabilistic_rag.py) from `docs/RAG/code` with `.venv/bin/python -B ch5_2_probabilistic_rag.py`.

```python
from math import isclose, prod


def mix(weights: tuple[float, ...], likelihoods: tuple[float, ...]) -> float:
    return sum(weight * value for weight, value in zip(weights, likelihoods, strict=True))


def sequence_likelihood(
    weights: tuple[float, ...], steps_by_document: tuple[tuple[float, ...], ...]
) -> float:
    return mix(weights, tuple(prod(steps) for steps in steps_by_document))


def token_likelihood(
    weights: tuple[float, ...], steps_by_document: tuple[tuple[float, ...], ...]
) -> float:
    per_step = zip(*steps_by_document, strict=True)
    return prod(mix(weights, step) for step in per_step)


def main() -> None:
    weights = (0.75, 0.25)
    complete_answer = (0.8, 0.1)
    steps_by_document = ((0.9, 0.2), (0.2, 0.9))
    complete = mix(weights, complete_answer)
    sequence = sequence_likelihood(weights, steps_by_document)
    token = token_likelihood(weights, steps_by_document)

    assert isclose(complete, 0.625)
    assert isclose(sequence, 0.18)
    assert isclose(token, 0.271875)
    assert isclose(mix((0.25, 0.75), complete_answer), 0.275)
    print(f"Complete answer mixture: {complete:.3f}")
    print(f"RAG-Sequence: {sequence:.6f}")
    print(f"RAG-Token: {token:.6f}")


if __name__ == "__main__":
    main()
```

```text
Complete answer mixture: 0.625
RAG-Sequence: 0.180000
RAG-Token: 0.271875
```

A prompt-based system that concatenates two passages into one request conditions on the *joint text it supplied*. It would need to evaluate separate document-conditioned distributions and combine them to implement either mixture above. For Alder, the practical lesson is that retrieval controls which evidence can reach the generator, while the generator and application still determine how it is used.

## Try it yourself

Return to the complete “16:00” example. An upstream error gives the current document weight 0.25 and the older one weight 0.75. The two answer likelihoods stay at 0.8 and 0.1. What happens to the mixture? What happens if only the old copy is kept and its retained weight is normalized to 1?

**Solution.** With both passages, the probability falls to `0.25 × 0.8 + 0.75 × 0.1 = 0.275`. With only the old copy, it is 0.1. The generator has not changed. Downweighting or removing the stronger evidence changes the mixture.

[Section 5.3](QA-5.3-core-rag-modules.md) builds the simpler prompt-based interface that Alder can observe and test stage by stage.

## Sources

- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks, Sections 2.1–2.5](https://arxiv.org/pdf/2005.11401#page=3), Lewis et al., 2020. Defines RAG-Sequence, RAG-Token, retrieval, training, and decoding.
- [Introduction to Probability: Law of Total Probability](https://www.probabilitycourse.com/chapter1/1_4_2_total_probability.php), Hossein Pishro-Nik. Derives the weighted sum of conditional probabilities over disjoint outcomes.

Verified on: 2026-12-17
