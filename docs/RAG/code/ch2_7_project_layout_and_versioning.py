import argparse
import json
import tomllib
from pathlib import Path


def build_request(settings: dict, prompt: str, question: str, evidence: str) -> dict:
    output_cap = settings["max_output_tokens"]
    if type(output_cap) is not int or output_cap <= 0:
        raise ValueError("max_output_tokens must be a positive integer")
    for key in ("model", "prompt_version"):
        if not isinstance(settings[key], str) or not settings[key].strip():
            raise ValueError(f"{key} must contain text")

    return {
        "model": settings["model"],
        "max_output_tokens": output_cap,
        "input": [
            {"role": "developer", "content": prompt},
            {"role": "user", "content": f"Evidence:\n{evidence}\nQuestion:\n{question}"},
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a local demo policy request")
    parser.add_argument("question", nargs="?", default="What is Depot A's weekday cutoff?")
    args = parser.parse_args()

    directory = Path(__file__).resolve().parent
    with (directory / "ch2_7_settings.toml").open("rb") as file:
        settings = tomllib.load(file)
    prompt = (directory / "ch2_7_dispatch_prompt.txt").read_text(encoding="utf-8").strip()
    if not prompt:
        raise ValueError("Prompt must contain text")

    request = build_request(settings, prompt, args.question, "A-2026 | weekday cutoff: 16:00.")
    summary = {
        "prompt_version": settings["prompt_version"],
        "model": request["model"],
        "max_output_tokens": request["max_output_tokens"],
        "user_message": request["input"][1]["content"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
