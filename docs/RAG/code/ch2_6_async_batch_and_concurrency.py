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
