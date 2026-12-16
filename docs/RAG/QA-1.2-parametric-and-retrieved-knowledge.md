# 1.2 What the model learned and what the service fetches

The Alder engineer pastes one sentence above the question from [Section 1.1](QA-1.1-next-token-prediction.md): “Depot A, weekdays: orders received before 16:00 qualify for same-day dispatch.” Now the assistant has enough text to answer the 16:05 question. No retraining took place between the two requests. What changed?

## An edit that takes effect on the next request

The model comes with **parameters**, numerical values learned during training and commonly called **weights**. The language skills and associations that the model can express through those values are often called **parametric knowledge**. The values are distributed across the model. There is no supported operation that opens a “Depot A cutoff” row in the weights and edits it. Even if the model can repeat an old policy, the source and effective date of that answer are hard to establish from the weights alone.

The pasted sentence is available by a second route. The handbook is an external record, independently editable and addressable. The service can fetch a passage at request time, commonly called **query time**, and include it among the tokens the model receives. In retrieval systems, this external store is called **non-parametric memory** because updates to its records need not require changing the generator's weights. A search component can have learned parameters of its own while the records it searches remain editable.

```text
              current depot handbook
                        |
                        v
question -> fetch the matching passage
    |                   |
    +------> question + passage -> same model -> answer
```

Follow the question through both paths. The weights help the model understand that 16:05 comes after 16:00 and that “before” establishes the limit. The passage supplies the depot, applicable days, and policy time the assistant should apply. Tomorrow, if Alder changes the cutoff to 15:30 and the service fetches the revised passage, the input changes while the weights stay fixed.

## From pasting to retrieval

Pasting works during a demo. In the support queue, the engineer would need to find a passage before asking every question. The missing component is a **retriever**, a part of the service that selects relevant material from a collection. A first version can look up the applicable handbook by depot. Later versions can search many documents and return passages. **Retrieval-augmented generation (RAG)** is the pattern of fetching external material and giving it to a model to help generate an answer. Chapter 5 develops the definition and its relationship to the original research formulation.

The additional route for information introduces decisions an engineer can inspect. Is the copy in search as current as the handbook? Does the passage apply to the requested depot and date? Can this employee access it? A source ID and version make it possible to trace the answer back to the passage the service used. Merely including a passage gives the model a chance to use it. An answer can still cite a passage that fails to support the claim.

## Try it yourself

The handbook changes from 16:00 to 15:30. The support assistant still says 16:00. What would you inspect before concluding that the model used its learned associations?

**Solution.** Check which handbook version was available to search, which passage the retriever returned, and what the application actually sent. A stale search copy could supply 16:00. A current passage returned by search could be omitted from the request. If the request contains only the correct 15:30 passage and the answer still says 16:00, investigate how the generator handled that evidence. The answer alone cannot identify the failure point.

An editable evidence store makes updates possible. [Section 1.3](QA-1.3-hallucinations-and-stale-knowledge.md) follows the cases where the answer still goes wrong.

## Sources

- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401), Lewis et al., 2020. Distinguishes parametric model memory from an external index and motivates updateability and provenance.
- [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165), Brown et al., 2020. Demonstrates inputs conditioning a model with fixed weights.

Verified on: 2026-12-16
