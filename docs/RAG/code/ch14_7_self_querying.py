import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from ch10_1_exact_vector_search import exact_top_k
from ch14_alder import CHUNKS, Search

search = Search()
QUESTION = "What about holidays for Depot A?"
for name, score in search(QUESTION, k=2):
    print(f"{score:.3f}  {name}")

LABELS = {
    "A-weekday": {"depot": "A", "day_type": "weekday"},
    "A-holiday": {"depot": "A", "day_type": "holiday"},
    "B-weekday": {"depot": "B", "day_type": "weekday"},
    "B-holiday": {"depot": "B", "day_type": "holiday"},
}

class QueryFilter(BaseModel):
    model_config = ConfigDict(extra="forbid")

    depot: Literal["A", "B"] | None = None
    day_type: Literal["weekday", "holiday"] | None = None


def parse_filter(model_output: str) -> QueryFilter | None:
    try:
        return QueryFilter.model_validate(json.loads(model_output))
    except (json.JSONDecodeError, ValidationError):
        return None

outputs = [
    '{"depot": "A", "day_type": "holiday"}',
    '{"depot": "C"}',
    '{"depot": "A", "tenant": "acme"}',
    "Depot A, holidays",
]
for text in outputs:
    print(parse_filter(text))

def eligible(wanted: QueryFilter) -> set[str]:
    conditions = wanted.model_dump(exclude_none=True)
    return {
        name
        for name in CHUNKS
        if all(
            LABELS.get(name, {}).get(field, value) == value
            for field, value in conditions.items()
        )
    }

def filtered_search(question: str, wanted: QueryFilter) -> list[str]:
    vector = tuple(search.encoder.encode([question])[0].tolist())
    hits = exact_top_k(vector, search.index, eligible(wanted), 2)
    return [name for name, _ in hits]


wanted = parse_filter(outputs[0])
print(sorted(eligible(wanted)))
print(filtered_search(QUESTION, wanted))

def agrees(question: str, wanted: QueryFilter) -> bool:
    if wanted.depot is None:
        return True
    return f"depot {wanted.depot.lower()}" in question.lower()


print(agrees(QUESTION, QueryFilter(depot="B")))
