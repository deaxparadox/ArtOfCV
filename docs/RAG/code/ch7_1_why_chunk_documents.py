from pathlib import Path

from tokenizers import Tokenizer


WEEKDAY = "Depot A / Weekday policy. Same-day dispatch closes at 15:30."
CARRIER = "Carrier staff scan each parcel and confirm its route before loading. "


def has_span(tokens: list[int], target: list[int]) -> bool:
    return any(tokens[i:i + len(target)] == target for i in range(len(tokens) - len(target) + 1))


def main() -> None:
    assets = Path(__file__).resolve().parent / ".venv" / "models" / "minilm"
    tokenizer = Tokenizer.from_file(str(assets / "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    target = tokenizer.encode("15:30", add_special_tokens=False).ids
    handbook = CARRIER * 35 + WEEKDAY
    full_ids = tokenizer.encode(handbook).ids

    tokenizer.enable_truncation(max_length=256)
    clipped_ids = tokenizer.encode(handbook).ids
    chunk_ids = tokenizer.encode(WEEKDAY).ids
    assert target and len(full_ids) > 256 and len(clipped_ids) == 256
    assert has_span(full_ids, target)
    assert not has_span(clipped_ids, target)
    assert has_span(chunk_ids, target)

    print(f"Whole handbook before truncation: {len(full_ids)} tokens")
    print(f"Whole handbook after truncation: {len(clipped_ids)} tokens")
    print("Cutoff remains in truncated handbook:", has_span(clipped_ids, target))
    print(f"Weekday chunk: {len(chunk_ids)} tokens; cutoff present={has_span(chunk_ids, target)}")


if __name__ == "__main__":
    main()
