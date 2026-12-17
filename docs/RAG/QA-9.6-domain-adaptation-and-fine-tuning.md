# 9.6 Decide whether Alder needs to adapt its encoder

Alder dispatchers say “make tonight’s truck.” The handbook calls the same service “same-day dispatch.” In [Section 9.5](QA-9.5-evaluating-embedding-candidates.md) the local encoder picked the holiday policy for one plain-language paraphrase. A missed query gives Alder a case to investigate. If failures recur around the same terms or distinctions even with complete, authorized evidence, changing how the model represents those phrases may help.

**Domain adaptation** changes a system to work better on a specialised collection or task. An alias in a lexical index, an approved glossary attached to a chunk, or a different off-the-shelf model can help before any training. **Fine-tuning** updates a pretrained model’s parameters with more examples. An encoder can be adapted with unlabelled domain text, for example by continuing an applicable pretraining objective, or with query and passage labels that directly teach the retrieval task. The labels tell the model which distinctions matter to Alder.

## 9.6 Choose comparisons that teach the desired distinction

| Role | Example from Alder |
| --- | --- |
| Anchor, the item to retrieve for | “Can a normal Monday order still make tonight’s truck from Depot A?” |
| Positive, evidence that answers it | Depot A’s weekday rule, 15:30. |
| Hard negative, a plausible but incorrect result | Depot A’s holiday rule, 13:00. |
| Easy negative | Printer guidance for E-4022. |

The printer guidance may already score well below both policies. It gives little feedback about day-type confusion. The holiday rule shares the depot, subject, and several words with the weekday rule. The model has to use “normal Monday” to separate them. The comparison is only valid if the scenario specifies that this Monday is an ordinary weekday under the policy. If a question is ambiguous, another result can be genuinely relevant. Such a passage becomes a **false negative** when training wrongly labels it irrelevant.

To see what updating an encoder would target, use an illustrative triplet loss. A **loss** is a number the training procedure tries to reduce. Say the weekday passage scores 0.62, the holiday passage scores 0.68, and the desired margin is 0.10. The penalty `max(0, 0.10 + negative_score - positive_score)` is 0.16. The positive must move above the negative by at least 0.10 to bring that case to zero. If the printer scores 0.11, its penalty is already zero. This example uses a similarity-based margin to show the decision. Actual training recipes can use different losses, including the contrastive approach in [Section 4.5](QA-4.5-contrastive-learning.md).

## 9.6 Test the change where it could hurt as well as help

Mine candidates from real retriever misses, then have reviewers confirm that the retrieved near match is unsuitable. For training methods that use other examples in a batch as negatives, check that two callers asking for the same evidence don’t turn each other’s positive into an apparent negative. Avoid copying restricted material into a training job whose data handling hasn’t been approved. A model checkpoint can itself become a sensitive artifact.

Keep a held-out evaluation, meaning cases excluded from training and setting choices. Split closely related questions and document versions together. Check the failures you intended to fix and the slices that used to work, including French queries, exact identifiers, holidays, and other depots. A model can learn the training examples while degrading elsewhere. A candidate that ships generally needs its own rebuilt document vectors, even with the same dimension. [Chapter 27](README.md#chapter-27-training-and-adapting-models-for-rag) returns to training design and evaluation in detail.

## Try it yourself

For “When do Depot A orders close?” should the holiday passage be a hard negative?

**Solution.** The wording does not distinguish ordinary weekdays from holidays. Depending on the product’s policy, both passages could support a conditional answer or the retriever could ask for day type. Use “on an ordinary Monday” before making the holiday passage a negative for this contrast.

Training is one way to change what a vector preserves. [Section 9.7](QA-9.7-long-context-embedders.md) examines what changes when the encoder can read much more of the handbook in the first place.

## Sources

- [Approximate Nearest Neighbor Negative Contrastive Learning for Dense Text Retrieval](https://arxiv.org/abs/2007.00808), Xiong and colleagues, 2020. Explains mining realistic negatives from retrieval results.
- [Loss Overview](https://sbert.net/docs/sentence_transformer/loss_overview.html), Sentence Transformers. Maps labeled pairs and triplets to training objectives.
- [Multilingual E5 Text Embeddings: A Technical Report](https://arxiv.org/abs/2402.05672), Wang and colleagues, 2024. Describes multilingual embedding pretraining and supervised fine-tuning.

Verified on: 2026-12-17
