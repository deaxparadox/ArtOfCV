# 2.3 Rate limits, timeouts, retries, and idempotency

Alder's policy API starts returning “too many requests” at shift change. Each client retries immediately. The failed attempts generate more traffic than the new support tickets, and answers take longer even after the brief spike has passed. At the same time, a model request times out after submission. The service cannot tell whether the provider received and billed it. The two failures call for different decisions.

## Give each attempt a stopping point

A **rate limit** bounds usage over time. A provider may count requests and tokens separately. A client can meet its request quota yet exceed its token quota by sending many large handbooks. `429 Too Many Requests` indicates that a rate limit was hit. `503 Service Unavailable` indicates that the server is temporarily unable to handle the request, for example because of overload or maintenance. Either status can carry a `Retry-After` header. This can be a number of seconds or an HTTP date after which the client ought to retry. Check the provider's error subtype too. Waiting does little if the account has exhausted a quota that requires an administrative fix.

A **timeout** limits how long the client waits for something. A connection timeout bounds how long it waits to establish a connection. A read timeout commonly bounds an idle period while waiting for data. Exact meanings depend on the HTTP client. For an entire user interaction, define a **deadline**, the absolute latest point at which the operation is still useful. A stream can keep delivering small chunks frequently enough to satisfy an idle timeout and still exceed that deadline. Track the time budget with a **monotonic clock**, which does not go backward when the system wall clock is adjusted.

## Slow retries down and decide when they are safe

With **exponential backoff**, the upper bound for waiting doubles after each failed attempt up to a cap. With **full jitter**, the client chooses a random wait between zero and that upper bound. This spreads retries that would otherwise cluster around identical deadlines. When the API supplies a `Retry-After` delay, treat it as a minimum and, where suitable, add a small random spread. Stop if waiting would use the remaining user budget. Retrying in both the application and a client library can multiply attempts, so pick one responsible layer or coordinate their limits.

A request is **idempotent** if repeating it has the same intended effect on the server as making it once. GET is defined as idempotent, so the demo repeats the policy GET on eligible failures. Observed results can still change between requests, and servers can log or account for every attempt. POST is generally not idempotent. A dropped connection can leave the client unable to tell whether a POST created a response. A second model call can be billed again or produce another answer. If an API documents support for an **idempotency key**, use the same key for the same logical operation across attempts and follow its payload, scope, and lifetime rules. A locally generated header alone cannot give a remote API deduplication semantics. When the server offers no such protection, decide whether to reconcile an ambiguous result or surface the uncertainty. Never apply a generic retry rule to a tool that creates a shipment.

## Reproduce a retry schedule without waiting

The Python 3.13 fixture passes a fake clock and sender to the retry loop. `deadline` is computed once. On every iteration, the remaining time reduces the per-attempt timeout with `min(1.0, remaining)`. A simulated reply takes 0.2 seconds. The first returns 429 with a retry-after delay of 1 second. The second returns 503 with no delay, and the third returns 200. The seeded pseudo-random generator provides a schedule you can inspect and repeat locally. In running services, avoid giving all clients the same jitter seed.

After a retryable failure, `retry_number` measures how many retries are being scheduled. `uniform(0, delay_cap)` chooses the extra wait. The retry loop refuses to sleep if the wait would consume all time left. It also stops after the configured number of attempts. If the sender raises `TimeoutError`, the code records that no response arrived. Because this function is for an idempotent GET, it can schedule another attempt if time remains. The fixture provides the retry-after value already parsed into seconds and models a sender that honors the timeout. Integrating a real HTTP client means translating its errors and enforcing the whole-operation deadline separately.

Run [`ch2_3_retries_timeouts_and_idempotency.py`](code/ch2_3_retries_timeouts_and_idempotency.py) from `docs/RAG/code` with `.venv/bin/python ch2_3_retries_timeouts_and_idempotency.py`.

```python
from collections.abc import Callable
from dataclasses import dataclass
from random import Random


@dataclass(frozen=True)
class Reply:
    status: int
    retry_after_seconds: float = 0.0


def retrieve(
    send: Callable[[float], Reply],
    now: Callable[[], float],
    sleep: Callable[[float], None],
    rng: Random,
    total_seconds: float,
) -> tuple[Reply | None, list[float]]:
    deadline = now() + total_seconds
    waits = []
    reply = None
    max_attempts = 3
    for retry_number in range(max_attempts):
        remaining = deadline - now()
        if remaining <= 0:
            break
        try:
            reply = send(min(1.0, remaining))
        except TimeoutError:
            reply = None

        if reply is not None and reply.status not in (429, 503):
            break
        if retry_number + 1 == max_attempts:
            break
        delay_cap = min(2.0, 0.5 * 2**retry_number)
        retry_after = reply.retry_after_seconds if reply is not None else 0.0
        wait = retry_after + rng.uniform(0.0, delay_cap)
        if wait >= deadline - now():
            break
        waits.append(wait)
        sleep(wait)
    return reply, waits


def simulate(
    responses: list[Reply | None], total_seconds: float
) -> tuple[str, list[float], int]:
    elapsed = 0.0
    attempts = 0

    def advance(seconds: float) -> None:
        nonlocal elapsed
        elapsed += seconds

    def send(timeout_seconds: float) -> Reply:
        nonlocal attempts
        response = responses[attempts]
        attempts += 1
        if response is None or timeout_seconds < 0.2:
            advance(timeout_seconds)
            raise TimeoutError
        advance(0.2)
        return response

    result, waits = retrieve(send, lambda: elapsed, advance, Random(7), total_seconds)
    status = f"HTTP {result.status}" if result is not None else "timeout"
    return status, [round(wait, 2) for wait in waits], attempts


def main() -> None:
    sequence = [Reply(429, 1), Reply(503), Reply(200)]
    recovered = simulate(sequence, 3.0)
    deadline_reached = simulate(sequence, 0.9)
    invalid_key = simulate([Reply(401)], 3.0)
    retry_timeout = simulate([None, Reply(200)], 3.0)
    repeated_timeout = simulate([None], 0.4)
    assert recovered == ("HTTP 200", [1.16, 0.15], 3)
    assert deadline_reached == ("HTTP 429", [], 1)
    assert invalid_key == ("HTTP 401", [], 1)
    assert retry_timeout == ("HTTP 200", [0.16], 2)
    assert repeated_timeout == ("timeout", [], 1)
    for name, (status, waits, attempts) in [
        ("Recovered", recovered),
        ("Short deadline", deadline_reached),
        ("Invalid key", invalid_key),
        ("Retried GET timeout", retry_timeout),
        ("Timeout at deadline", repeated_timeout),
    ]:
        print(f"{name}: {status}, {attempts} attempt(s), waits={waits}")


if __name__ == "__main__":
    main()
```

```text
Recovered: HTTP 200, 3 attempt(s), waits=[1.16, 0.15]
Short deadline: HTTP 429, 1 attempt(s), waits=[]
Invalid key: HTTP 401, 1 attempt(s), waits=[]
Retried GET timeout: HTTP 200, 2 attempt(s), waits=[0.16]
Timeout at deadline: timeout, 1 attempt(s), waits=[]
```

Notice that the deadline can prevent a second attempt even when the retry count still allows one. The 401 case makes a single attempt because repeating the same bad credentials is unlikely to fix the failure.

## Try it yourself

The first response is 429 with a retry-after delay of 4 seconds. The user has 2 seconds left before the operation's deadline. Would scheduling a retry be appropriate for that request? If the underlying operation was a model POST that timed out, would the same retry rule apply?

**Solution.** The client returns the current failure within the deadline. A background task could wait if it has its own budget and retry policy. For a timed-out POST, the client first needs to account for the possibility that the provider accepted it. Retry only under the endpoint's documented semantics and Alder's decision about duplicate work.

A request can hit token limits even when attempts are well spaced. [Section 2.4](QA-2.4-token-counting-and-budgeting.md) calculates the size before sending it.

## Sources

- [RFC 9110: HTTP Semantics](https://www.rfc-editor.org/rfc/rfc9110.html), June 2022. Defines idempotent methods, 503, and the two forms of Retry-After.
- [RFC 6585: 429 Too Many Requests](https://www.rfc-editor.org/rfc/rfc6585.html#section-4), April 2012. Defines the status and optional Retry-After guidance.
- [Timeouts, retries, and backoff with jitter](https://builder.aws.com/content/3EumjoZascWd1oZiEgL8ORlv3qE/timeouts-retries-and-backoff-with-jitter), Amazon Builders' Library, December 2019. Explains timeout scope, retry amplification, capped backoff, jitter, and safe retries.
- [OpenAI API: Rate limits](https://developers.openai.com/api/docs/guides/rate-limits). Describes separately metered request and token limits and failed request usage.

Verified on: 2026-12-16
