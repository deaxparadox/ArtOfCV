# 2.6 Async requests, concurrency limits, and batch jobs

Alder has twenty overnight evaluation tickets to run against a policy update, and staff are asking live questions at the same time. A loop that sends one model request and waits for the whole reply spends much of its time idle. Sending everything at once can tie up connections and consume the live service's quota. The system needs a way to overlap waiting while keeping the amount of work in flight under control.

## Why overlap helps

**Concurrency** means several tasks can be in progress at once. **Parallelism** means work actually runs at the same instant, such as on separate CPU cores. A Python service can overlap network requests with an **event loop**, which schedules work when a task is ready to run. An `async def` function defines a **coroutine**, a function whose execution can suspend and resume. At `await`, a coroutine can yield control while waiting for an operation. That lets the loop start another request or process a completed response. Calling a blocking HTTP client inside the coroutine keeps that event-loop thread waiting. Use an asynchronous HTTP client, or put truly blocking work in an appropriate worker.

Alder chooses at most two in-flight evaluation requests in the local demonstration. A **semaphore** is a counter of available permits. Entering `async with semaphore` waits for a free permit and acquires one before the network call. Leaving the context releases it, including when the call fails. If A and B each hold a permit, C waits outside the call. When B finishes, C can start even while A remains in flight.

This limits simultaneous work, not how often the next request starts. Two slots turning over every 100 ms could begin about 20 calls per second under steady ideal conditions. Account quotas can still require a distinct rate limiter, a component that controls work admitted over time. Share the appropriate quotas across replicas of the service. For a large submission, bound the waiting queue or feed a fixed number of workers. A semaphore alone does not stop the application from creating millions of waiting tasks. Include queue time in the ticket's deadline when the result is time-sensitive.

## Keep the result tied to the ticket

The Python 3.13 fixture uses four tickets with simulated waiting times. `TaskGroup` starts one task per ticket and waits for the group when its block exits. The limit of two controls the simulated provider calls. `active` increments immediately before the simulated wait and decrements in a `finally` block. `peak_active` records the largest observed overlap. A known provider failure is captured as an outcome for its ticket. Unexpected exceptions can propagate and cancel sibling tasks in the group. Each result is saved under a ticket ID, so completion order cannot swap answers between tickets.

Run [`ch2_6_async_batch_and_concurrency.py`](code/ch2_6_async_batch_and_concurrency.py) from `docs/RAG/code` with `.venv/bin/python ch2_6_async_batch_and_concurrency.py`.

```python
import asyncio


class SimulatedProvider:
    def __init__(self) -> None:
        self.active = 0
        self.peak_active = 0

    async def answer(self, delay: float, fail: bool) -> str:
        self.active += 1
        self.peak_active = max(self.peak_active, self.active)
        try:
            await asyncio.sleep(delay)
            if fail:
                raise ConnectionError("fixture connection closed")
            return "cutoff: 16:00"
        finally:
            self.active -= 1


async def main() -> None:
    jobs = [
        ("ticket-A", 0.04, False),
        ("ticket-B", 0.01, False),
        ("ticket-C", 0.01, True),
        ("ticket-D", 0.01, False),
    ]
    slots = asyncio.Semaphore(2)
    provider = SimulatedProvider()
    outcomes = {}

    async def run_ticket(ticket_id: str, delay: float, fail: bool) -> None:
        async with slots:
            try:
                outcomes[ticket_id] = await provider.answer(delay, fail)
            except ConnectionError:
                outcomes[ticket_id] = "connection failed"

    async with asyncio.TaskGroup() as tasks:
        for ticket_id, delay, fail in jobs:
            tasks.create_task(run_ticket(ticket_id, delay, fail))

    assert provider.peak_active == 2
    assert provider.active == 0
    assert outcomes["ticket-C"] == "connection failed"
    assert outcomes["ticket-D"] == "cutoff: 16:00"
    print("Peak in-flight calls:", provider.peak_active)
    for ticket_id, _, _ in jobs:
        print(f"{ticket_id}: {outcomes[ticket_id]}")


if __name__ == "__main__":
    asyncio.run(main())
```

```text
Peak in-flight calls: 2
ticket-A: cutoff: 16:00
ticket-B: cutoff: 16:00
ticket-C: connection failed
ticket-D: cutoff: 16:00
```

The example's peak of two demonstrates the limiter under the fixture. The artificial sleeps stand in for network wait. The result does not claim a production speedup. Under real traffic, measure waiting time and provider error rates at each limit.

## Send an offline batch when the deadline permits it

A **batch API** accepts many requests as a job and returns their results later. A client that awaits several independent live HTTP calls is still using the individual endpoints. A batch job has a separate submission and result lifecycle, often with its own limits and delivery window. OpenAI's Batch API is an example. It accepts JSON Lines, a format with one JSON value per line, and labels requests with a `custom_id` the client uses to join outputs to inputs. Result order can differ from submission order. Track per-item failures and resubmit only eligible items according to the retry rules from [Section 2.3](QA-2.3-retries-timeouts-and-idempotency.md). For Alder, the overnight evaluation can use a batch job. A user waiting for a cutoff needs the interactive path.

## Try it yourself

Ticket B completes first and C fails. What happens if the application attaches results to ticket IDs by zipping the submission list with a list appended in completion order?

**Solution.** B's result can be incorrectly attached to A, and C's failure can be attributed to a different ticket. Store an explicit ticket ID with every outcome and join by that ID. The same principle applies when reading a provider's batch output file.

Now the same API code is needed in experiments, overnight evaluations, and the online service. [Section 2.7](QA-2.7-project-layout-and-versioning.md) moves the shared behavior into a repeatable project.

## Sources

- [Python 3.13: Coroutines and tasks](https://docs.python.org/3.13/library/asyncio-task.html). Defines coroutine execution and TaskGroup behavior on success, failure, and cancellation.
- [Python 3.13: Synchronization primitives](https://docs.python.org/3.13/library/asyncio-sync.html#asyncio.Semaphore). Describes semaphore permits and the async context-manager pattern.
- [OpenAI API: Batch API](https://developers.openai.com/api/docs/guides/batch). Describes JSON Lines jobs, batch limits, custom IDs, and output ordering.
- [OpenAI API: Rate limits](https://developers.openai.com/api/docs/guides/rate-limits). Distinguishes time-window quotas including request and token limits.

Verified on: 2026-12-16
