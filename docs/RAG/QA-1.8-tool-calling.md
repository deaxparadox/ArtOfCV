# 1.8 Tool calling connects the model to a retriever

Alder's first service searches before every answer. That works for cutoff questions and wastes a handbook lookup when someone asks, “Can you rephrase that for a customer?” The team wants to make search available on demand. The model can propose a search, while the application retains control of what is executed and what evidence enters the next request.

## The request for data and the data itself

**Tool calling**, also called **function calling** for a function-shaped tool, lets the model produce a structured request to invoke a capability described by the application. A tool definition describes the tool name, what it does, and the accepted arguments. A **retriever** is the component that locates relevant information. The function `lookup_depot_policy` can give the model a narrow way to ask that component for the applicable policy.

```text
question + tool definition -> model
                                 |
                                 v
                       tool call + arguments
                                 |
                                 v
                 application validates and searches
                                 |
                                 v
                    tool result + call ID -> model
                                              |
                                              v
                                      supported answer
```

Walk through “Can Depot A still send my part at 16:05 on a weekday?” The first model response may be a tool call named `lookup_depot_policy` with a depot argument of `A`. The service decodes the arguments, checks that the requested function and argument shape are allowed, and applies the employee's permissions. It calls its search code only after those checks. The tool returns the source ID and the 16:00 weekday rule. The application supplies that result to the model, associated with the original call ID. The model can now generate an answer from the retrieved policy. If the search returns no applicable record, the model should say the evidence is insufficient.

Alder can keep its simple policy flow as a fixed search when the application already knows a lookup is mandatory. An optional tool is useful when some requests require investigation and others are routine writing tasks. That flexibility adds a model round trip whenever the tool is called. It also makes the routing decision something to evaluate. Instrument it separately so the team can tell a skipped lookup from an empty result.

## Run the application side of one tool call

The Python 3.13 fixture supplies the tool call that a model might return. `call_id` links the reply to that call. `json.loads` parses the arguments, and the handler verifies the shape before it reads `depot`. The `allowed_depots` argument represents permissions supplied by the application from a verified employee identity. The model cannot expand those permissions by changing its tool arguments. For a permitted depot, the dictionary `get` method returns the record or `None` when the depot lacks a policy. The tool response carries a result or an error plus the same ID. The fixture models the execution boundary with local data. It does not invoke a model or a live retriever.

Run [`ch1_8_tool_calling.py`](code/ch1_8_tool_calling.py) from `docs/RAG/code` with `.venv/bin/python ch1_8_tool_calling.py`.

```python
import json


POLICIES = {
    "A": {"source_id": "A-2026", "weekday_cutoff": "16:00"},
    "B": {"source_id": "B-2026", "weekday_cutoff": "17:00"},
}


def execute_lookup(name: str, raw_arguments: str, allowed_depots: set[str]) -> dict:
    if name != "lookup_depot_policy":
        return {"error": "unknown_tool"}

    try:
        arguments = json.loads(raw_arguments)
    except json.JSONDecodeError:
        return {"error": "invalid_arguments"}

    if not isinstance(arguments, dict) or set(arguments) != {"depot"}:
        return {"error": "invalid_arguments"}
    depot = arguments["depot"]
    if not isinstance(depot, str):
        return {"error": "invalid_arguments"}
    if depot not in allowed_depots:
        return {"error": "access_denied"}

    policy = POLICIES.get(depot)
    if policy is None:
        return {"error": "policy_not_found"}
    return {"policy": policy}


def submit_tool_result(
    call_id: str, name: str, arguments: str, allowed_depots: set[str]
) -> dict[str, str]:
    result = execute_lookup(name, arguments, allowed_depots)
    return {
        "type": "function_call_output",
        "call_id": call_id,
        "output": json.dumps(result),
    }


def main() -> None:
    name = "lookup_depot_policy"
    allowed_depots = {"A"}
    allowed = submit_tool_result("call_1", name, '{"depot":"A"}', allowed_depots)
    denied = submit_tool_result("call_2", name, '{"depot":"B"}', allowed_depots)
    invalid = submit_tool_result("call_3", name, '{"depot":"B","role":"manager"}', allowed_depots)
    for reply in [allowed, denied, invalid]:
        print(reply["call_id"], reply["output"])

    assert json.loads(allowed["output"])["policy"]["weekday_cutoff"] == "16:00"
    assert json.loads(denied["output"]) == {"error": "access_denied"}
    assert json.loads(invalid["output"]) == {"error": "invalid_arguments"}


if __name__ == "__main__":
    main()
```

```text
call_1 {"policy": {"source_id": "A-2026", "weekday_cutoff": "16:00"}}
call_2 {"error": "access_denied"}
call_3 {"error": "invalid_arguments"}
```

When the same employee asks for B, the second result is denied before the dictionary lookup. An application can also bound the number of tool calls and the time available per request so that ambiguous questions and repeated empty results lead to a controlled response.

## Try it yourself

The model requests a lookup for Depot B and supplies an extra argument, `"role": "manager"`. Which part of the handler decides what happens?

**Solution.** The argument-shape check rejects the extra field. If the model retries with only `"depot": "B"`, the application checks the employee's allowed depots and still denies access. The model's tool choices can ask for evidence. Permission comes from the service's verified user context.

The tool call adds another stage before an answer becomes visible. [Section 1.9](QA-1.9-streaming-latency-and-cost.md) measures where that time goes.

## Sources

- [Function calling](https://developers.openai.com/api/docs/guides/function-calling). Documents tool definitions, application-side execution, and associating function outputs with call IDs.
- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401), Lewis et al., 2020. Describes the roles of retrieval and generation in a combined system.
- [Python 3.13: JSON encoder and decoder](https://docs.python.org/3.13/library/json.html). Documents argument decoding used by the local fixture.

Verified on: 2026-12-16
