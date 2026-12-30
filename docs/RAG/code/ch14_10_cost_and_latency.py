import asyncio
import time


async def stage(seconds: float, result: str) -> str:
    await asyncio.sleep(seconds)
    return result


async def timed(label: str, work) -> None:
    started = time.perf_counter()
    await work
    print(f"{label:28}{time.perf_counter() - started:.1f} s")

async def one_after_another() -> None:
    await stage(0.4, "rewrite")
    await stage(0.5, "variants")
    for name in ("original", "variant 1", "variant 2"):
        await stage(0.1, name)


asyncio.run(timed("everything in sequence", one_after_another()))

async def searches_together() -> None:
    await stage(0.4, "rewrite")
    await stage(0.5, "variants")
    await asyncio.gather(
        stage(0.1, "original"),
        stage(0.1, "variant 1"),
        stage(0.1, "variant 2"),
    )


asyncio.run(timed("searches in parallel", searches_together()))

def needs_rewrite(message: str, has_history: bool) -> bool:
    words = message.casefold().split()
    return has_history and (len(words) < 5 or words[0] == "and")


print(needs_rewrite("and on holidays?", True))
print(needs_rewrite("What time do Depot A weekday orders close?", True))

async def rewrite_or_original(message: str, model_seconds: float) -> str:
    try:
        return await asyncio.wait_for(
            stage(model_seconds, f"rewritten: {message}"), timeout=0.3
        )
    except TimeoutError:
        return message


async def deadline_demo() -> None:
    for model_seconds in (0.1, 2.0):
        print(await rewrite_or_original("and on holidays?", model_seconds))


asyncio.run(timed("fast call, then slow call", deadline_demo()))

for calls in (1, 3, 10):
    print(f"{calls:2} calls: {1 - 0.99 ** calls:.1%} of requests slow")

def cost(requests: int, read: int, written: int) -> float:
    return requests * (read * 1 + written * 4) / 1_000_000


print(f"always rewrite: {cost(1_000_000, 300, 30):.0f} units")
print(f"rewrite 30%:    {cost(300_000, 300, 30):.0f} units")
