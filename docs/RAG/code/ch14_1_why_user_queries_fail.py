from ch14_alder import CHUNKS, Search


def rank_of(search: Search, query: str, needed: str) -> int:
    names = [name for name, _ in search(query, k=len(CHUNKS))]
    return names.index(needed) + 1

search = Search()

message = "my label thing is showing E4022"
for name, score in search(message, k=3):
    print(f"{score:.3f}  {name}")
print("E-4022 rank:", rank_of(search, message, "E-4022"))

fixed = "my label thing is showing E-4022"
for name, score in search(fixed, k=2):
    print(f"{score:.3f}  {name}")

message = "and on holidays?"
for name, score in search(message, k=3):
    print(f"{score:.3f}  {name}")
print("A-holiday rank:", rank_of(search, message, "A-holiday"))

message = ("my parcel arrived crushed and also how long "
           "do I have to send it back?")
for name, score in search(message, k=3):
    print(f"{score:.3f}  {name}")
for needed in ("damaged", "returns"):
    print(needed, "rank:", rank_of(search, message, needed))
