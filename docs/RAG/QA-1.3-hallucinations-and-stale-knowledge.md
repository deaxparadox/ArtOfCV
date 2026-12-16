# 1.3 Why fluent answers can be wrong, stale, or unsupported

Three Alder support tickets contain the same answer: “Depot A ships until 18:00.” One request carried no handbook excerpt. Another carried a superseded handbook. The third carried the current weekday policy, which says 16:00. The customer received the same mistake in all three cases. Each requires a different repair.

## Plausibility has a different job from evidence

A **hallucination** is a generated claim that is false or fabricated. In a source-based assistant, engineers also track **unsupported claims**, statements that the material supplied to the model does not justify. These categories overlap. If the assistant guessed 16:00 and happened to be right, the answer would be accurate but unsupported. Conversely, when it says 18:00 based on a superseded document, it may faithfully report that document and still give the customer the wrong answer. [Section 1.2](QA-1.2-parametric-and-retrieved-knowledge.md) introduced the two routes by which information can reach the response.

Why guess a time at all? The model in [Section 1.1](QA-1.1-next-token-prediction.md) learned to predict plausible continuations. The phrasing of a business policy can be predictable even when a particular depot's time is arbitrary. Later training can teach a model to follow instructions and say when it is unsure. One analysis of hallucinations identifies evaluation incentives as a further source of guessing. When evaluations reward an occasional correct guess and treat honest uncertainty as a failure, systems that guess can score better even while making more confident errors. That is one mechanism, alongside gaps in training data, ambiguous questions, and difficulty using supplied evidence.

## Freshness and access are different problems

A **training cutoff** is the approximate date after which information is generally missing from a particular model's training data, where that date is reported. It gives little assurance about a specific fact from before the date. The fact may have been absent, contradictory, or hard to learn. A depot revision issued after training cannot already be represented as a learned update in that fixed model. A current handbook supplied at request time can nevertheless inform its answer.

The internal handbook poses a second problem. If it was absent from training, the base model has no learned access to that document. A model checkpoint also has no inherent connection to Alder's document store. The application can give it authorized excerpts through the request or provide a tool to fetch them, as [Section 1.8](QA-1.8-tool-calling.md) will show. A newer public training cutoff says little about access to private operational data.

| What the generator received | What to investigate |
|---|---|
| No applicable handbook passage | Whether search ran, whether the right document was available, and whether the system should have abstained |
| The old 18:00 policy | Which copy search indexed and how the app selects the effective version for the order date |
| The current 16:00 policy | Whether the passage is unambiguous and the model follows and cites it |

To investigate, compare the returned passage with the final request. A system can fetch appropriate evidence and then omit it when assembling the request. Keep the expected answer, retrieved evidence, actual request, and model output distinguishable in a test case. That gives the support team a way to reproduce the mistake at the right boundary. The team can then add a case where the correct behavior is **abstention**, an explicit response that available evidence is insufficient.

## Try it yourself

The model quotes the correct 16:00 cutoff, but its cited passage discusses Depot B. Is the answer ready to show as verified?

**Solution.** No. The displayed citation gives no evidence about Depot A. Check whether the authorized Depot A passage was present and whether the cited source supports the particular claim. In a service that requires support, report insufficient evidence if the applicable passage is missing.

Once the application knows what evidence belongs in a request, it still has to fit it there. [Section 1.4](QA-1.4-context-window.md) develops that budget.

## Sources

- [Why Language Models Hallucinate](https://arxiv.org/abs/2509.04664), Kalai et al., 2025. Analyzes statistical causes of confident errors and incentives that can reward guessing.
- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401), Lewis et al., 2020. Discusses limits of updating model knowledge and the role of external evidence.

Verified on: 2026-12-16
