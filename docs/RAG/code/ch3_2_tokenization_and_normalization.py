import re
import unicodedata


TOKEN = re.compile(r"\b[a-z]+-[0-9]+\b|[^\W_]+")
STOP_WORDS = {"the", "is", "at"}


def analyze(text: str, *, drop_stop_words: bool = False) -> list[str]:
    normalized = unicodedata.normalize("NFC", text.casefold())
    terms = TOKEN.findall(normalized)
    if drop_stop_words:
        return [term for term in terms if term not in STOP_WORDS]
    return terms


def main() -> None:
    error = analyze("E-4021: Label printer offline.")
    policy = analyze("The Depot A cutoff is at 16:00.", drop_stop_words=True)
    accent = analyze("CAFE\u0301")
    assert error == ["e-4021", "label", "printer", "offline"]
    assert policy == ["depot", "a", "cutoff", "16", "00"]
    assert accent == analyze("Café") == ["café"]
    assert analyze("E\u20114021") == ["e", "4021"]
    assert analyze("dispatching dispatches") == ["dispatching", "dispatches"]
    print("Error terms:", error)
    print("Policy terms after stop words:", policy)
    print("Composed term:", accent)


if __name__ == "__main__":
    main()
