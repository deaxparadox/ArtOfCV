# 1.5 Prompts, message roles, and examples

The cutoff excerpt now fits. Yet a support engineer asks, “What if I'm the depot manager?” and the assistant invents a manager override. The handbook covers weekday dispatch. It says nothing about approval exceptions. Alder needs to communicate what the assistant should do when the evidence runs out.

## Give each part of the request a job

A **prompt** is the input supplied to the model to guide the response. A chat-style request organizes it into **messages**, each with a role and content. A **user** message presents the end user's query or supplied data. An **assistant** message represents a previous model turn or an example answer provided by the application. An instruction role, sometimes called **system**, conveys governing instructions. Role names and precedence depend on the API. For example, OpenAI's Responses guide uses a **developer** message for reusable application instructions that take priority over user messages, while OpenAI's Model Spec also distinguishes the system-level instructions set by OpenAI.

Start with the rule Alder needs: answer depot policy questions only when an applicable passage supports the answer. Cite the passage ID. If evidence is missing, say so. If the available passages disagree and the effective date cannot resolve them, describe the conflict. The developer message is the place for those application policies. The current question and relevant handbook excerpt go into the input as data. Assign source IDs in the application so citations can be checked later.

Compare “Be factual” with “For a depot-policy claim, cite a supplied passage with the same depot and applicable date. If none supports the claim, say the evidence is insufficient.” The second gives the model observable criteria. The application can also test part of the contract. For example, a response citing `A-2026` can be checked for the presence of that ID in the request. Whether the passage supports the full claim is a further question.

## Show the decision with a small example

A **few-shot prompt** includes a small number of input-output examples. Alder can demonstrate a supported answer and an abstention. Here, the example user provides an A passage but asks about B. The following assistant message demonstrates what it looks like to decline a policy claim with insufficient evidence. In a second example, the question matches the passage and the example gives the cutoff with its citation. The live question comes last. These few examples teach the response pattern in the request, without changing the weights.

In Python 3.13, `messages` holds ordered dictionaries with a `role` and `content`. The two demonstrations come from fixed application text. `format_question` inserts the source text after an evidence label and the query after a question label. When there is no passage, it supplies an explicit missing-evidence marker. The final assertion checks that the live question is the last user message. This script builds and inspects a message list locally. It does not measure whether any model follows the instructions. Keep authorization and checks on critical actions in application code.

Run [`ch1_5_prompts_and_roles.py`](code/ch1_5_prompts_and_roles.py) from `docs/RAG/code` with `.venv/bin/python ch1_5_prompts_and_roles.py`.

```python
RULE = (
    "Use only the evidence supplied with the current question for depot policy. "
    "Cite a supporting passage ID. Say evidence is insufficient when applicable "
    "support is missing. Describe unresolved conflicts."
)
PASSAGE = "A-2026 | Depot A weekday dispatch cutoff: 16:00."


def format_question(question: str, passage: str | None) -> str:
    evidence = passage if passage is not None else "(No passages supplied.)"
    return f"Evidence:\n{evidence}\nQuestion:\n{question}"


def build_messages(question: str, passage: str | None) -> list[dict[str, str]]:
    return [
        {"role": "developer", "content": RULE},
        {"role": "user", "content": format_question("What is B's cutoff?", PASSAGE)},
        {"role": "assistant", "content": "The supplied evidence is insufficient."},
        {"role": "user", "content": format_question("What is A's cutoff?", PASSAGE)},
        {"role": "assistant", "content": "Depot A's weekday cutoff is 16:00 [A-2026]."},
        {"role": "user", "content": format_question(question, passage)},
    ]


def main() -> None:
    question = "Does a manager override Depot A's cutoff?"
    messages = build_messages(question, PASSAGE)
    assert messages[-1] == {"role": "user", "content": format_question(question, PASSAGE)}
    assert "(No passages supplied.)" in build_messages(question, None)[-1]["content"]
    print("Role order:", " -> ".join(message["role"] for message in messages))
    print(messages[-1]["content"])


if __name__ == "__main__":
    main()
```

```text
Role order: developer -> user -> assistant -> user -> assistant -> user
Evidence:
A-2026 | Depot A weekday dispatch cutoff: 16:00.
Question:
Does a manager override Depot A's cutoff?
```

Few-shot examples consume context. A repeated example that always answers with Depot A could teach the wrong shortcut, so include an example with an inapplicable passage and evaluate on questions outside the prompt. The source block's delimiters aid readability. Your application still controls which content is trusted and whether retrieved text can lead to an action.

## Try it yourself

The team adds five examples, each closing with “According to A-2026.” What problem could show up when the live question is about a different depot?

**Solution.** The model may repeat the demonstrated citation pattern even when the source is inapplicable. Vary the source IDs and include missing-evidence and mismatched-depot cases. Verify that emitted IDs occur among the passages supplied for the live question, then check that those passages actually support the claims.

A clearer prompt shapes the model's next-token scores. [Section 1.6](QA-1.6-sampling-controls.md) explains how the generation settings turn those scores into a response.

## Sources

- [Text generation: Message roles and instruction following](https://developers.openai.com/api/docs/guides/text#message-roles-and-instruction-following). Describes OpenAI's developer, user, and assistant messages.
- [OpenAI Model Spec: Chain of command](https://model-spec.openai.com/2026-10-29.html#chain_of_command). Distinguishes instruction authority and the role of supplied data.
- [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165), Brown et al., 2020. Studies learning a response pattern from demonstrations in context.

Verified on: 2026-12-16
