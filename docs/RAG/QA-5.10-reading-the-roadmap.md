# 5.10 Read the roadmap through a single RAG request

Alder has a prototype that retrieves and cites one policy. Before putting it in front of the support desk, the team asks why a three-column PDF sometimes yields unusable excerpts, how to measure what search is missing, and whether an employee could see another depot’s restricted handbook. Each question belongs to a different boundary in the same pipeline. Use the roadmap to follow those boundaries rather than treating every topic as another component to install.

## Build the smallest complete path

[Part 1](README.md#part-1-the-naive-rag-pipeline-built-end-to-end), Chapters 6–13, starts at the source. Chapter 6 asks how to bring PDFs, wikis, and APIs into the corpus without losing important text. Chapter 7 chooses passage boundaries. Chapter 8 gives each passage an identity and the metadata needed to scope a query. Chapters 9 and 10 add practical embedding and indexing choices. Chapters 11 and 12 make those artifacts usable at request time by selecting evidence, organizing it into a prompt, and generating a response. [Chapter 13](README.md#chapter-13-your-first-end-to-end-rag-system) ties the path together and gives the reader a baseline to improve.

Keep one inspection point at each boundary. Check whether the parsed handbook still has the weekday clause, whether an eligible passage contains it, whether the retriever returned it, whether the prompt included it, and whether the answer preserves its scope. The stage where it disappears tells you where to read next. This follows the same separation introduced in [Section 5.8](QA-5.8-rag-workflow-phases.md).

## Improve the stage that fails

| What you observe in Alder’s trace | Where the roadmap goes deeper |
|---|---|
| The corpus contains the policy, but the query misses it or ranks a distractor higher. | [Part 2, Chapters 14–23](README.md#part-2-advanced-retrieval), develops query transformation, hybrid search, reranking, and retrieval over multiple representations and sources. |
| The best passage reaches the model but its answer omits the day type, cites the wrong sentence, or blends two versions. | [Part 3, Chapters 24–28](README.md#part-3-generation-reasoning-and-training), studies grounding, attribution, training, and reasoning with imperfect evidence. |
| The first result reveals which source to search next. | [Part 4, Chapters 29–33](README.md#part-4-agentic-rag), covers retrieval workflows where later calls depend on earlier results. |
| The team sees mistakes but cannot tell which changes help, or where errors are introduced. | [Part 5, Chapters 34–40](README.md#part-5-evaluation), builds judgments, metrics, diagnostic tests, and continuous evaluation. |
| The policy takes too long to appear, request latency is unpredictable, or operating cost grows. | [Part 6, Chapters 41–48](README.md#part-6-production-engineering), develops staging, freshness, access control, observability, and operational trade-offs. |
| A passage crosses a permissions boundary, or fetched content contains instructions the model could mistake for a trusted directive. | [Part 7, Chapters 49–53](README.md#part-7-security-privacy-and-safety), examines trust boundaries, privacy, and protective controls. |

The order is useful for learning because later chapters have a working baseline to build on. Real projects still need access control and evaluation early. Restrict the first prototype’s test corpus to approved data and label a few representative tickets before evaluating which technique to add. The week when the cutoff changes and the generator sees a mixture of policies will then be an interpretable failure. It gives the team a regression case, an observation, and a stage to improve.

[Parts 8 and 9](README.md#part-8-applications-and-tooling), Chapters 54–58, connect those mechanisms to applications, tools, and research directions. [Chapter 59](README.md#chapter-59-putting-it-all-together) asks readers to assemble the parts into a capstone. The [question banks](README.md#part-11-question-banks) offer practice with both fundamentals and diagnosing failures. Return to the trace when a new technique sounds promising. It should explain which stage can improve and what you will measure to tell.

## Try it yourself

Alder’s index returns the current weekday passage at rank 1. The prompt trace also contains the passage. The generator replies “15:30 every day,” citing the correct ID. Which investigation should you start with?

**Solution.** Start with generation and claim support in Part 3. The passage ID was retrieved and included, so replacing the retriever would not explain why the answer generalized weekdays to every day. Build an evaluation case in Part 5 that scores the exact scope of the claim and what the cited passage supports.

A useful RAG system connects the right question to the right evidence and keeps that connection visible all the way to the answer. [Chapter 6](QA-6-data-sources-and-ingestion.md) begins where the connection first becomes possible: getting usable source material into the corpus.

## Sources

- [Retrieval-Augmented Generation for Large Language Models: A Survey](https://arxiv.org/abs/2312.10997), Gao et al., 2024 revision. Gives a stage-based view of RAG architectures and common evaluation issues.
- [Enabling Large Language Models to Generate Text with Citations](https://aclanthology.org/2023.emnlp-main.398/), Gao et al., 2023. Illustrates separate evaluation of answer correctness and citation support.
- [RAG and Generative AI](https://learn.microsoft.com/en-us/azure/search/retrieval-augmented-generation-overview), Microsoft Learn. Connects ingestion, search, and generation in an application workflow.

Verified on: 2026-12-17
