# 2.2 The lifecycle of a model request and its stream

Alder's lookup now returns the 16:00 policy. The backend sends the employee's question and the excerpt to a generator. The browser sees the first few words, but the connection drops before the citation arrives. Should the service mark the ticket answered because it received an HTTP success status?

## A request can start successfully and still fail

A **completion** is an output generated from supplied input. In a chat-style operation, the request supplies messages with roles, as in [Section 1.5](QA-1.5-prompts-and-roles.md). A provider may also expose a Responses endpoint accepting messages and other inputs. In a typical call, the application constructs the request, serializes it as JSON, and submits it to the HTTPS endpoint. The provider checks authentication and request limits, may queue the work, and processes the input before generating. With a non-streaming call, the client waits to receive a complete response payload. It then examines the response status and output type and validates the fields it intends to use. [Section 2.5](QA-2.5-validating-model-outputs.md) applies these checks to Alder's typed reply.

With streaming enabled, the initial HTTP status covers the opening response. If the provider responds using **Server-Sent Events (SSE)**, successive events carry progress and fragments over an open connection. [Section 1.9](QA-1.9-streaming-latency-and-cost.md) measured first text and completion from such events. Here, the issue is correctness. The stream can finish successfully, fail with an explicit event, end incomplete, or disappear before any terminal event. A partial answer may be useful as a draft, but Alder should save a verified reply only after the provider's terminal success signal and the application's own validation.

```text
send request -> status and headers -> read events
                                        |
                      +-----------------+----------------+
                      v                                  v
                terminal success                  failure or EOF
                      |                                  |
                      v                                  v
               validate then save                keep draft only
```

## Separate reading events from deciding what they mean

SSE frames messages with blank lines. Within an event, each `data:` line contributes a payload fragment. If several `data:` lines occur, join their values with newlines before decoding the payload. A line beginning with a colon is a comment. The protocol permits other fields too. The application in this section only uses the data field and interprets its JSON as a Responses-style event. Socket reads can divide a line or contain several lines. This example receives decoded text lines from a local string fixture, which is the level at which its parser operates. A real adapter obtains complete lines from the HTTP library and checks the response status and media type before handing them over. Chat Completions and Responses use different payload fields and termination conventions. Choose an adapter that matches the endpoint.

The generator function `data_events` uses `yield` to hand each completed event to its caller as soon as a blank line is found. `parts` holds the pending data lines for just one event. After delivery, it is cleared so the next event starts fresh. In `read_reply`, text deltas append to `pieces`. A completed event returns the accumulated text with a success status. A failed or incomplete event returns its own status with the text collected so far. **End of file (EOF)** means the reader received no more data. Reaching EOF without a terminal event yields `disconnected`, even if the draft happens to look complete.

Run [`ch2_2_request_lifecycle_and_streaming.py`](code/ch2_2_request_lifecycle_and_streaming.py) from `docs/RAG/code` with `.venv/bin/python ch2_2_request_lifecycle_and_streaming.py`.

```python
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
```

```text
completed: Depot A cutoff: 16:00.
disconnected: Depot A cutoff: 16:00.
incomplete: Depot A cutoff: 16:00.
```

The first two cases produce identical text. The difference comes from the event after the text. The last test ends without the blank line that would dispatch its pending event, so even that final payload is discarded. The fixture uses Python 3.13 and contains no real HTTP stream. It doesn't implement browser reconnection or replay. In a live service, treat a resumed or repeated model request as an operation with possible extra cost and partial output, which [Section 2.3](QA-2.3-retries-timeouts-and-idempotency.md) examines.

## Try it yourself

The assistant starts with “Depot A's cutoff is 16:00,” and then receives `response.incomplete` because it hit an output limit. The draft looks correct. What should Alder retain and what would it need before marking the ticket answered?

**Solution.** Keep the text as a draft if the product displays provisional results. Mark the invocation incomplete. A fresh attempt or an endpoint-supported continuation may supply a completed output, but the service still needs to validate the required citation before publishing a verified answer.

## Sources

- [Text generation](https://developers.openai.com/api/docs/guides/text). Describes model request inputs and response output.
- [Streaming API responses](https://developers.openai.com/api/docs/guides/streaming-responses). Documents Responses streaming events, including text deltas and completion.
- [HTML Living Standard: Parsing an event stream](https://html.spec.whatwg.org/multipage/server-sent-events.html#parsing-an-event-stream). Defines event framing, data lines, comments, and behavior when the stream ends.

Verified on: 2026-12-16
