# 5.4 REALM, RAG, RETRO, and the origins of retrieval-augmented models

Alder’s developer can replace the search function and keep the language model unchanged. Reading early RAG papers, she finds descriptions of specialized training, document probabilities, and passages retrieved during generation. The systems share an idea: provide an editable store of text that can influence prediction. To see how those papers relate to the support service, follow where each one connects that store.

## Teach the model to benefit from looking things up

**Pretraining** is the broad training a model undergoes before adapting it to particular tasks. In REALM, the 2020 **Retrieval Augmented Language Model** work, the researchers included retrieval in pretraining. They used **masked language modeling**: hide part of a text and train the model to predict what was hidden. A retrieved document can provide a clue to the missing information. The learning signal encourages the retriever to favor documents that help predict the masked text even when the training data provides no explicit label for the supporting document. The system also used retrieval during fine-tuning and inference.

For a hypothetical Alder example, take “Depot A’s dispatch cutoff is [masked].” Given retrieval during training, a policy with “16:00” can make predicting the hidden value easier. This example explains the objective. It is separate from the Wikipedia and question-answering data used in REALM. The transferable idea is that learning can reward a retriever for the usefulness of what it finds, beyond whether the text happens to share a keyword.

## Give alternative passages a role in the answer

Lewis and colleagues’ 2020 **Retrieval-Augmented Generation** paper used a pretrained neural retriever over a Wikipedia index and a pretrained model that turns an input sequence into generated output. The model was adapted to knowledge-intensive tasks by fine-tuning. The paper combines document-conditioned predictions by marginalizing over retrieved passages in the two ways developed in [Section 5.2](QA-5.2-probabilistic-rag.md). An output answer can provide the training signal even when there is no label specifying the exact document to use. The paper fine-tuned its query encoder and generator while leaving the document encoder and index fixed during that training. That choice avoided repeatedly re-embedding the corpus as the document encoder changed.

Alder’s question and handbook passage fit the informal “retrieve and answer” story. To reproduce this research architecture, however, the generator would produce separate predictions conditioned on individual documents, and the system would combine those predictions according to explicit document weights. Feeding multiple excerpts to a hosted model in one request is a different mechanism, with a shared practical goal.

## Retrieve while predicting a long sequence

**RETRO**, the Retrieval-Enhanced Transformer reported by Borgeaud and colleagues in 2022, retrieves passages from a large text database based on similarity to preceding chunks of text. A **chunk** is a span of text handled as a unit. In RETRO, later output tokens can attend to retrieved neighbor text through **cross-attention**, an operation that lets the model’s current representation use information from a separate sequence. The paper used a frozen retrieval encoder and trained the architecture to incorporate this evidence as it predicted text.

To understand when the difference matters, consider a generated troubleshooting guide that shifts from dispatch to printers. A retrieval scheme tied to the original question gets a document set for that initial need. A scheme searching by preceding chunks can use the text generated so far as the lookup signal for later portions. In RETRO this lookup is part of the trained architecture. An application-level agent that chooses to call a search tool mid-task can also find new evidence during a workflow, but it implements the decision and the evidence delivery differently.

| System | Where retrieval enters | How the generator receives evidence |
|---|---|---|
| REALM | Pretraining, task adaptation, and inference | The model learns to use retrieved text to predict masked or task-specific outputs. |
| Original RAG | Task fine-tuning and inference | Separate predictions over candidate passages contribute to sequence or token probabilities. |
| RETRO | Text prediction over chunks | Retrieved neighbors enter the model through chunked cross-attention. |
| Alder’s prompt-based approach | Application request workflow | The application assembles authorized excerpts in the generator’s input. |

These designs answer different engineering questions. Alder can ship a small prompt-based baseline using existing models and evaluate the resulting search and evidence use. Experimenting with a research architecture requires access to the relevant training or decoding machinery. Both rely on the same possibility that external text can supply information the weights alone may not provide.

## Try it yourself

Alder adds a hosted model to its keyword search. The application retrieves three passages and inserts them into one prompt. Which early research idea is visible, and what extra capability would it need for RAG-Sequence?

**Solution.** The external passages condition generation, the idea common to the research approaches above. RAG-Sequence would additionally need separate complete-answer likelihoods for each candidate passage and a way to combine them with document weights. One prompt containing all three passages does not perform that calculation.

This family of designs helps explain why the handbook can change independently of the model. [Section 5.5](QA-5.5-why-use-rag.md) turns that property into practical release and debugging decisions.

## Sources

- [Retrieval Augmented Language Model Pre-Training](https://proceedings.mlr.press/v119/guu20a.html), Guu et al., 2020. Describes REALM and its masked-language retrieval signal.
- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/pdf/2005.11401#page=3), Lewis et al., 2020. Describes the two marginalization variants, trainable query encoder, and fixed document index.
- [Improving Language Models by Retrieving from Trillions of Tokens](https://proceedings.mlr.press/v162/borgeaud22a.html), Borgeaud et al., 2022. Explains RETRO’s preceding-chunk lookup and chunked cross-attention.
- [RAG and Generative AI](https://learn.microsoft.com/en-us/azure/search/retrieval-augmented-generation-overview), Microsoft Learn. Describes orchestration of search results and generation in a prompt-based application.

Verified on: 2026-12-17
