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
