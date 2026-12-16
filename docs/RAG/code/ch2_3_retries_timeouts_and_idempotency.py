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
