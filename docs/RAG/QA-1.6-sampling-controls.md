# 1.6 Sampling, output budgets, and stopping

Alder tests the same depot question repeatedly. One answer says, “The weekday cutoff is 16:00.” Another starts, “On weekdays, Depot A stops accepting same-day orders at 16:00.” Both are supported. For a third variant, the model chooses a different hour. The team wants less variation without mistaking consistency for accuracy.

## From scores to a token

At a given generation step, the model produces raw scores called **logits**, one per candidate token. The **softmax** operation turns scores into probabilities: exponentiate each score, add the results, and divide each by that sum. This makes the probabilities sum to one. A **decoding strategy** decides what to do with them. **Greedy decoding** always selects the highest-scoring token at the current step. **Sampling** draws a token randomly according to its probability. Greedy decoding can make the same locally best choice even when the whole resulting answer is wrong.

**Temperature** scales the logits before softmax. With positive temperature `T`, dividing scores by `T` changes the gaps. Lower values magnify the gaps and concentrate probability on higher scores. Higher values shrink the gaps and distribute probability more evenly. For a greedy mode, use the API's documented setting. A temperature of zero in some APIs is a control convention for a deterministic-style choice, not a value to divide by in the formula. Identical hosted requests can still vary across runs because providers can change model or serving behavior.

**Top-p**, also called **nucleus sampling**, limits the choices by cumulative probability. Sort candidates by probability and retain the smallest prefix whose probabilities add up to at least `p`. Keep the candidate that crosses the threshold. Renormalize the retained probabilities before drawing. At a single illustrative step, suppose “16”, “18”, and “17” have probabilities 0.53, 0.32, and 0.15. At `p=0.80`, keep the first two because 0.53 is below the threshold and 0.85 crosses it. Top-p retains a number of candidates that can change from step to step.

## Inspect the choices before drawing

The local Python 3.13 example fixes the same three logits so you can isolate the effect of changing temperature. In `probabilities`, subtracting the largest logit before taking exponentials keeps the largest exponent at zero. That improves numerical stability and leaves the ratios after normalization unchanged. The function expects a nonempty mapping of finite scores. In `nucleus`, `sorted` orders the pairs by probability and `kept` records tokens until crossing the threshold. The function uses a validated probability distribution and `0 < p <= 1`. The final dictionary divides each retained probability by the retained mass. This is a one-step calculation. The script reports candidate weights and does not draw a token or predict an answer.

Run [`ch1_6_sampling_controls.py`](code/ch1_6_sampling_controls.py) from `docs/RAG/code` with `.venv/bin/python ch1_6_sampling_controls.py`.

```python
from math import exp, isclose


def probabilities(logits: dict[str, float], temperature: float) -> dict[str, float]:
    if temperature <= 0:
        raise ValueError("Sampling temperature must be positive")
    highest = max(logits.values())
    weights = {
        token: exp((score - highest) / temperature)
        for token, score in logits.items()
    }
    total = sum(weights.values())
    return {token: weight / total for token, weight in weights.items()}


def nucleus(distribution: dict[str, float], p: float) -> dict[str, float]:
    if not 0 < p <= 1:
        raise ValueError("p must be in (0, 1]")
    ranked = sorted(distribution.items(), key=lambda item: item[1], reverse=True)
    kept = {}
    mass = 0.0
    for token, probability in ranked:
        kept[token] = probability
        mass += probability
        if mass >= p:
            break
    return {token: probability / mass for token, probability in kept.items()}


def main() -> None:
    logits = {"16": 2.0, "18": 1.5, "17": 0.7}
    warm = probabilities(logits, 1.0)
    cold = probabilities(logits, 0.25)
    for label, distribution in [("Warm", warm), ("Cold", cold)]:
        kept = nucleus(distribution, 0.80)
        print(label, {token: round(value, 3) for token, value in distribution.items()})
        print("  top-p:", {token: round(value, 3) for token, value in kept.items()})
        assert isclose(sum(kept.values()), 1.0)
    assert list(nucleus(warm, 0.80)) == ["16", "18"]
    assert nucleus(cold, 0.80) == {"16": 1.0}
    assert nucleus(warm, 0.50) == {"16": 1.0}


if __name__ == "__main__":
    main()
```

```text
Warm {'16': 0.532, '18': 0.323, '17': 0.145}
  top-p: {'16': 0.622, '18': 0.378}
Cold {'16': 0.877, '18': 0.119, '17': 0.005}
  top-p: {'16': 1.0}
```

The colder case concentrates enough probability on “16” that it crosses 0.80 on its own. If “18” had the highest logit, cooling would instead emphasize “18.” With a factual workload, measure evidence use and unsupported answers separately from variation across repeated calls.

## How a response ends

The model can emit an **end-of-sequence token**, a special vocabulary marker that ends a sequence. A **maximum output token** setting sets a ceiling on generation. It helps bound cost and waiting time, and a low cap can leave a sentence or structured response incomplete. A **stop sequence** is a caller-specified delimiter that ends generation on a supporting model and API when the delimiter is matched. Stopping at the first newline can be suitable for a one-line answer, but it can cut off a citation on the second line. Check the endpoint's control names, stop behavior, and termination status. Some models also count internal reasoning tokens toward the output ceiling.

## Try it yourself

Keep the warm example and change `p` from 0.80 to 0.50. Which candidates remain, and would this change fix an incorrect passage in the request?

**Solution.** “16” alone crosses 0.50. The change affects which candidates can be drawn from the current model scores. If the request carries the old 18:00 passage, the scores themselves can favor the stale answer. You would still need to fix the evidence supplied to the model.

Sampling shapes the words a model produces. [Section 1.7](QA-1.7-structured-outputs.md) adds a stronger requirement for the shape of a response a service will parse.

## Sources

- [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751), Holtzman et al., 2020. Introduces nucleus sampling and contrasts decoding strategies.
- [Transformers 5.7.0: Generation](https://huggingface.co/docs/transformers/v5.7.0/en/main_classes/text_generation). Documents temperature, top-p, output limits, and stop strings for that library version.
- [Reasoning models: Controlling costs](https://developers.openai.com/api/docs/guides/reasoning#controlling-costs). Explains how one API counts reasoning tokens toward its generation limit.

Verified on: 2026-12-16
