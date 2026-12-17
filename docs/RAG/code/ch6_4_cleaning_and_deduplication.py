from hashlib import sha256
from unicodedata import normalize

from ch3_2_tokenization_and_normalization import analyze


BOILERPLATE = {"Alder Operations", "Download handbook", "Internal handbook"}
POLICY = (
    "Depot A weekday dispatch cutoff is 16:00.\n"
    "Use the order intake timestamp in the depot time zone. "
    "Orders received before the cutoff qualify for same day dispatch. "
    "The carrier desk handles pickup and returns after the collection window."
)


def clean(raw: bytes) -> str:
    text = normalize("NFC", raw.decode("utf-8-sig", errors="strict"))
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    kept = [line for line in text.split("\n") if line.strip() not in BOILERPLATE]
    return "\n".join(kept).strip("\n")


def duplicate_key(body: str, access_group: str, policy_version: str) -> tuple[str, str, str]:
    digest = sha256(body.encode("utf-8")).hexdigest()
    return access_group, policy_version, digest


def shingles(text: str, width: int = 3) -> set[tuple[str, ...]]:
    if width <= 0:
        raise ValueError("Shingle width must be positive")
    terms = analyze(text)
    return {tuple(terms[i:i + width]) for i in range(len(terms) - width + 1)}


def jaccard(left: set, right: set) -> float | None:
    union = left | right
    return len(left & right) / len(union) if union else None


def main() -> None:
    original = clean(("Alder Operations\r\n" + POLICY + "\r\nInternal handbook").encode())
    mirror = clean(("Download handbook\n" + POLICY).encode("utf-8-sig"))
    revision = clean(POLICY.replace("16:00", "15:30").encode())
    original_key = duplicate_key(original, "dispatch", "r1")
    same_copy = original_key == duplicate_key(mirror, "dispatch", "r1")
    other_scope = original_key == duplicate_key(mirror, "finance", "r1")
    overlap = jaccard(shingles(original), shingles(revision))

    assert same_copy and not other_scope
    assert duplicate_key(revision, "dispatch", "r2")[-1] != original_key[-1]
    assert overlap is not None and 0.75 < overlap < 1.0
    assert jaccard(shingles(""), shingles("")) is None
    print("Same cleaned text and scope:", same_copy)
    print("Same grouping across different scopes:", other_scope)
    print(f"Old vs revised policy shingle similarity: {overlap:.3f}")

    try:
        clean(b"cutoff: \xff")
    except UnicodeDecodeError:
        print("Invalid UTF-8: detected")
    else:
        raise AssertionError("Bad bytes should surface as a decoding failure")


if __name__ == "__main__":
    main()
