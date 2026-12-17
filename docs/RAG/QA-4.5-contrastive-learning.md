# 4.5 Contrastive learning, positive pairs, and hard negatives

Alder’s first-stage model often finds the right topic. It still puts a holiday dispatch rule ahead of the weekday policy. Before tuning the model, the team considers what its examples have actually taught it. If every wrong answer in training is about a printer, finding a dispatch document is enough to score well. The training task never asked the model to choose between two dispatch rules.

## Construct a comparison the model can learn from

**Contrastive learning** trains representations by comparing inputs that should match with inputs that should rank lower for the task. For a question about accepting orders on an ordinary weekday, the current weekday policy forms a **positive pair** with the query. A printer runbook is a **negative pair**, a pair judged irrelevant for this training example. A **hard negative** is a wrong candidate that looks plausible to the current retriever. The holiday rule shares terms and topic, so it tests a distinction the printer example does not.

For one training step, compute the dot product of the query vector with each candidate. Divide by a positive **temperature**, which changes how concentrated the comparison is. Apply **softmax**, which exponentiates the values and divides by their sum to produce a distribution over this candidate set. The **cross-entropy loss** for one designated positive is minus the natural logarithm of its softmax probability. If the positive has probability near 1, that loss is small. If it is outranked or must compete with several close alternatives, the loss rises. This distribution is used to teach the model which candidate should win the example. It is not a calibrated measure of answer confidence in production.

## Watch one update narrow an incorrect margin

The small exercise freezes both document vectors and treats the query coordinates as the parameters we can update. The weekday document vector is `(0.6, 0.8)`. The holiday one is `(0.8, 0.6)`. With query `(1, 0)`, the raw scores are 0.6 and 0.8. The holiday document wins. At temperature 0.5, the logits are 1.2 and 1.6. The positive probability is about 0.401. The loss gives the optimizer substantial reason to change those scores.

In this two-candidate case the **gradient**, the direction and size of fastest increase in loss with respect to the query coordinates, is `p_negative × (negative - positive) / temperature`. To see why, the derivative of cross-entropy with respect to each logit is its predicted probability minus its target label. That gives `p_positive - 1` for the positive and `p_negative` for the negative. They are opposites because the probabilities sum to one. Each dot-product logit changes with the query by its document vector divided by temperature. Combining these two terms gives the expression above.

Subtract a small multiple of that gradient. The query moves toward the positive document and away from the negative in the direction `positive - negative`. The **learning rate** is that step multiplier. This small step reduces the holiday advantage without necessarily reversing the ranking immediately. Compare with using the printer document at `(-1, 0)`. Its original score is −1, making it much easier to distinguish. The positive already has high probability, so that comparison has less influence in this fixture.

The Python 3.13 example uses the dot helper from [Section 4.3](QA-4.3-similarity-measures.md). `pair_loss` subtracts the larger logit before exponentiating, so the ratio stays the same while the largest exponential is 1. `gradient_step` applies one update using `zip` to walk the three vectors coordinate by coordinate. It updates an illustrative query vector. In an embedding model, gradients propagate through the encoder to change its learned weights, so updates can affect many future queries or documents.

Run [`ch4_5_contrastive_learning.py`](code/ch4_5_contrastive_learning.py) from `docs/RAG/code` with `.venv/bin/python -B ch4_5_contrastive_learning.py`.

```python
from math import exp, hypot, log

from ch4_3_similarity_measures import dot


def pair_loss(query: tuple, positive: tuple, negative: tuple, temperature: float):
    positive_logit = dot(query, positive) / temperature
    negative_logit = dot(query, negative) / temperature
    offset = max(positive_logit, negative_logit)
    a = exp(positive_logit - offset)
    b = exp(negative_logit - offset)
    return offset + log(a + b) - positive_logit, b / (a + b)


def gradient_step(
    query: tuple, positive: tuple, negative: tuple, temperature: float, rate: float
) -> tuple[tuple[float, ...], float]:
    _, negative_probability = pair_loss(query, positive, negative, temperature)
    weight = negative_probability / temperature
    gradient = tuple(weight * (n - p) for p, n in zip(positive, negative, strict=True))
    updated = tuple(q - rate * g for q, g in zip(query, gradient, strict=True))
    return updated, hypot(*gradient)


def main() -> None:
    query = (1.0, 0.0)
    weekday = (0.6, 0.8)
    holiday = (0.8, 0.6)
    printer = (-1.0, 0.0)
    temperature = 0.5
    before, _ = pair_loss(query, weekday, holiday, temperature)
    updated, hard_gradient = gradient_step(query, weekday, holiday, temperature, 0.5)
    _, easy_gradient = gradient_step(query, weekday, printer, temperature, 0.5)
    after, _ = pair_loss(updated, weekday, holiday, temperature)

    assert after < before
    assert dot(updated, weekday) - dot(updated, holiday) > dot(query, weekday) - dot(query, holiday)
    assert hard_gradient > easy_gradient
    print(f"Holiday comparison loss: {before:.3f} -> {after:.3f}")
    print(f"Updated query: ({updated[0]:.3f}, {updated[1]:.3f})")
    print(f"Gradient lengths: hard={hard_gradient:.3f}, easy={easy_gradient:.3f}")


if __name__ == "__main__":
    main()
```

```text
Holiday comparison loss: 0.913 -> 0.857
Updated query: (0.880, 0.120)
Gradient lengths: hard=0.339, easy=0.140
```

## Supply useful negatives without corrupting the task

A training **batch** is a group of examples processed together. With **in-batch negatives**, each query’s paired document is its positive and documents paired with other queries become additional negative candidates. This saves encoding work. If two support questions have the same applicable policy, one query’s positive can become the other’s **false negative**. The loss would then push apart inputs the product wants to retrieve together. Check duplicates, accept multiple valid sources where the objective supports it, and avoid treating every unjudged passage as wrong.

Teams can **mine hard negatives** by running a retriever over training queries and reviewing its highest-ranked wrong candidates. The weekday and holiday rules are useful only when the query clearly specifies the day type. Keep separate held-out questions so that evaluating the tuned model measures behavior beyond the examples that taught it. If training changes the document encoder, rebuild the document embeddings before comparing them with queries from the new model.

## Try it yourself

A query says, “How do I clear E-4021 if it comes back?” You know both the main runbook and its follow-up are useful. Should you use the follow-up as a hard negative because it is currently ranked below the main runbook?

**Solution.** No. Its current rank describes model behavior, while the label describes relevance to the query. Mark both relevant if they both support the task, and choose a plausible wrong passage such as an E-4022 procedure. That trains the distinction Alder actually needs.

Contrastive training helps shape the comparison. [Section 4.6](QA-4.6-dense-sparse-and-multi-vector.md) compares the kinds of representations that comparison can operate on.

## Sources

- [Dense Passage Retrieval for Open-Domain Question Answering](https://aclanthology.org/2020.emnlp-main.550/), Karpukhin et al., 2020. Describes contrastive passage selection with in-batch and hard negatives.
- [RocketQA](https://arxiv.org/abs/2010.08191), Qu et al., 2021. Investigates cross-batch negatives and the need to remove false negatives.
- [SimCSE](https://aclanthology.org/2021.emnlp-main.552/), Gao, Yao, and Chen, 2021. Shows contrastive learning and the use of different kinds of supervision for sentence embeddings.

Verified on: 2026-12-16
