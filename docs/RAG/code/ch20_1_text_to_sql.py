from ch20_alder import SCHEMA, build_database

QUESTION = "Which Alder orders promised in November were late?"
REFERENCE = """
SELECT order_id FROM shipments
WHERE company = 'alder'
  AND promised_on BETWEEN '2026-11-01' AND '2026-11-30'
  AND (delivered_on > promised_on
       OR (delivered_on IS NULL AND promised_on < :today))
ORDER BY order_id"""


def run(db, sql: str, today: str = "2026-11-30") -> list[tuple]:
    return db.execute(sql, {"today": today}).fetchall()


if __name__ == "__main__":
    db = build_database()
    print(run(db, REFERENCE))


INSTRUCTIONS = f"""Write one SQLite SELECT statement and nothing else.
{SCHEMA}
Meanings:
- company is 'alder' or 'birch'. This user works for Alder.
- Dates are text, YYYY-MM-DD. Use :today for the current date.
- delivered_on is NULL until delivery.
- An order is late if delivered_on > promised_on, or delivered_on is
  NULL and promised_on < :today.
- "Which orders" means return order_id only, ordered by order_id."""


def write_sql(client, question: str) -> str:
    response = client.beta.messages.create(
        model="claude-opus-5-6",
        max_tokens=4000,
        output_config={"effort": "medium"},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        system=INSTRUCTIONS,
        messages=[{"role": "user", "content": question}],
    )
    if response.stop_reason != "end_turn":
        raise RuntimeError(f"no query: {response.stop_reason}")
    text = "".join(b.text for b in response.content if b.type == "text")
    return text.strip()


from types import SimpleNamespace as NS


def fake_client(*replies: str):
    queue = list(replies)

    def create(**request):
        block = NS(type="text", text=queue.pop(0))
        return NS(stop_reason="end_turn", content=[block])

    return NS(beta=NS(messages=NS(create=create)))


if __name__ == "__main__":
    sql = write_sql(fake_client(REFERENCE), QUESTION)
    print(run(db, sql))


if __name__ == "__main__":
    from ch13_2_wiring_the_rag_pipeline import FlanGenerator

    local = FlanGenerator()
    print(repr(local(f"{SCHEMA}\nQuestion: {QUESTION}\nSQL:")))


CANDIDATES = {
    "forgot undelivered": """
        SELECT order_id FROM shipments WHERE company = 'alder'
        AND promised_on LIKE '2026-11-%'
        AND delivered_on > promised_on ORDER BY order_id""",
    "no month, no NULL": """
        SELECT order_id FROM shipments WHERE company = 'alder'
        AND delivered_on > promised_on ORDER BY order_id""",
    "forgot the company": """
        SELECT order_id FROM shipments
        WHERE promised_on LIKE '2026-11-%'
        AND (delivered_on > promised_on
             OR (delivered_on IS NULL AND promised_on < :today))
        ORDER BY order_id""",
}


def ids(rows) -> list:
    return [row[0] for row in rows]


if __name__ == "__main__":
    wanted = run(db, REFERENCE)
    for label, sql in CANDIDATES.items():
        got = run(db, sql)
        print(f"{label:19}{len(got)} rows {ids(got)} "
              f"{'right' if got == wanted else 'WRONG'}")


import sqlite3


def answer(db, client, question: str, attempts: int = 2):
    prompt = question
    for _ in range(attempts):
        sql = write_sql(client, prompt)
        try:
            return sql, run(db, sql)
        except sqlite3.Error as error:
            print("failed:", error)
            prompt = f"{question}\nThis query failed: {sql}\nError: {error}"
    return None, None


if __name__ == "__main__":
    client = fake_client("SELECT id FROM shipments", REFERENCE)
    sql, rows = answer(db, client, QUESTION)
    print(ids(rows))
