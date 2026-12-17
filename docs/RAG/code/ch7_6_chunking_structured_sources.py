import ast

import pymupdf

from ch6_3_document_parsing import add_handbook_pages, read_grid


CODE = """from functools import cache

@cache
def weekday_cutoff():
    return "15:30"

async def fetch_bulletin():
    return "holiday"
"""


def row_chunks(rows: list[tuple[str, ...]]) -> list[str]:
    headers, *body = rows
    return [
        " | ".join(f"{column}: {value}" for column, value in zip(headers, row, strict=True))
        for row in body
    ]


def function_chunks(source: str) -> list[tuple[str, int, int, str]]:
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    chunks = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            start = min([node.lineno, *(decorator.lineno for decorator in node.decorator_list)])
            end = node.end_lineno
            if end is None:
                raise ValueError("Function is missing its end line")
            body = "".join(lines[start - 1:end])
            chunks.append((node.name, start, end, body))
    return chunks


def main() -> None:
    with pymupdf.open() as handbook:
        add_handbook_pages(handbook)
        table_chunks = row_chunks(read_grid(handbook[1]))
    assert table_chunks[0] == "Depot: Depot A | Day type: Weekday | Cutoff: 15:30"
    assert table_chunks[1].endswith("Day type: Holiday | Cutoff: 13:00")

    functions = function_chunks(CODE)
    assert [item[:3] for item in functions] == [
        ("weekday_cutoff", 3, 5), ("fetch_bulletin", 7, 8),
    ]
    assert functions[0][3].startswith("@cache")
    print("Weekday row:", table_chunks[0])
    print("Holiday row:", table_chunks[1])
    for name, start, end, body in functions:
        ast.parse(body)
        print(f"{name}: lines {start}-{end}, first line={body.splitlines()[0]!r}")


if __name__ == "__main__":
    main()
