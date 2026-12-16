import tiktoken


def main() -> None:
    text = "Depot A cutoff: 16:00."
    encoding = tiktoken.get_encoding("cl100k_base")
    token_ids = encoding.encode(text)
    pieces = [encoding.decode_single_token_bytes(token_id) for token_id in token_ids]

    print("Whitespace pieces:", len(text.split()))
    print("Tokens:", len(token_ids))
    print("IDs:", token_ids)
    print("Bytes:", pieces)
    assert encoding.decode(token_ids) == text
    assert len(token_ids) > len(text.split())


if __name__ == "__main__":
    main()
