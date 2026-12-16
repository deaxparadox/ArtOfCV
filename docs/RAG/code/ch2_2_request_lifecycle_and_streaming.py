import json
from collections.abc import Iterable, Iterator
from io import StringIO


def data_events(lines: Iterable[str]) -> Iterator[str]:
    parts = []
    for raw_line in lines:
        line = raw_line.rstrip("\r\n")
        if not line:
            if parts:
                yield "\n".join(parts)
                parts.clear()
            continue

        name, separator, value = line.partition(":")
        if name == "data":
            parts.append(value.removeprefix(" ") if separator else "")


def read_reply(lines: Iterable[str]) -> tuple[str, str]:
    pieces = []
    for payload in data_events(lines):
        event = json.loads(payload)
        kind = event["type"]
        if kind == "response.output_text.delta":
            pieces.append(event["delta"])
        elif kind in ("response.completed", "response.incomplete", "response.failed"):
            return kind.removeprefix("response."), "".join(pieces)
        elif kind == "error":
            return "failed", "".join(pieces)
    return "disconnected", "".join(pieces)


def main() -> None:
    draft = (
        ": keep-alive\r\n"
        'data: {"type":"response.output_text.delta",\r\n'
        'data: "delta":"Depot A cutoff: 16:00."}\r\n\r\n'
    )
    completed = draft + 'data: {"type":"response.completed"}\n\n'
    incomplete = draft + 'data: {"type":"response.incomplete"}\n\n'

    for stream, expected in [(completed, "completed"), (draft, "disconnected"),
                             (incomplete, "incomplete")]:
        status, text = read_reply(StringIO(stream, newline=None))
        assert (status, text) == (expected, "Depot A cutoff: 16:00.")
        print(f"{status}: {text}")

    assert read_reply(StringIO(draft.rstrip("\r\n") + "\r\n", newline=None)) == (
        "disconnected", ""
    )


if __name__ == "__main__":
    main()
