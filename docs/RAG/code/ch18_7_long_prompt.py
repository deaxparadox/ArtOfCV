FULL, WRITE, READ = 4.00, 5.00, 0.20  # dollars per million tokens


def long_prompt(corpus: int, cached: bool) -> float:
    return corpus * (READ if cached else FULL) / 1_000_000


def retrieval(k: int, chunk: int) -> float:
    return k * chunk * FULL / 1_000_000


if __name__ == "__main__":
    for corpus in (5_000, 200_000):
        print(f"{corpus:7} tokens: cached ${long_prompt(corpus, True):.4f}, "
              f"uncached ${long_prompt(corpus, False):.4f}")
    print(f"20 chunks of 900:  ${retrieval(20, 900):.4f}")
    print(f"5 chunks of 900:   ${retrieval(5, 900):.4f}")
    print(f"cache write, 200k: ${200_000 * WRITE / 1_000_000:.2f}")
