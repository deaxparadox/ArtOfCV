# 2.7 From a notebook to a repeatable script and service

Alder's analyst evaluates a new abstention prompt in a notebook. Its latest cells use `dispatch-v2`, but the support service still sends the older wording and a different output cap. The analysis is valuable. The result simply cannot tell the team what will happen in production until both entry points use the same request builder.

## Reuse the behavior across entry points

A **notebook** puts executable cells, outputs, and explanatory text in one document. It is good for inspecting individual passages and trying changes interactively. Running cells out of order can leave variables in memory that the saved sequence never initializes. Restart the notebook's execution process, called its **kernel**, and run the cells in order before presenting an experiment. Exporting the current prompt by hand into another service still leaves two places for the same policy to drift.

A **script** has a repeatable entry point and explicit inputs. Alder can run one from the terminal to evaluate a known collection of tickets. A **service** is a running process handling requests from other programs. It adds server concerns such as authentication, request cancellation, deadlines, and concurrent access. Let the notebook, script, and service all call a shared function that builds the model request. The server can decide where the authorized evidence comes from and how it will make the provider call. The request builder only needs inputs such as the question, evidence, and the chosen profile.

```text
notebook --+
script ----+--> request builder --> request data
service ---+        ^      ^
                    |      |
               prompt file  runtime profile
```

With just a few files, a module can expose this function without a larger package structure. As the project grows, separate the code that makes provider calls, the request-building logic, versioned prompts and profiles, and evaluation fixtures. A **fixture** is a known input or output used for a repeatable check. Keep CLI or web handlers as entry points that call the shared logic. Importing common code should not start a service, parse command-line arguments, or make an API call.

## Put the knobs and instructions in files

The [profile](code/ch2_7_settings.toml) uses TOML, a human-readable configuration format. It names a fictional model and gives the prompt a version label and a generation cap. These are behavior settings. Store secrets outside the files, following [Section 2.1](QA-2.1-http-json-and-api-keys.md).

```toml
model = "alder-demo-model"
prompt_version = "dispatch-v2"
max_output_tokens = 60
```

The [prompt file](code/ch2_7_dispatch_prompt.txt) holds the application instructions for this example.

```text
Answer policy questions from the supplied evidence.
If the evidence is insufficient, say so and avoid promising dispatch.
```

The Python 3.13 example loads both files relative to the script. `Path(__file__).resolve().parent` gives the directory containing the script, so it can find the assets when launched from a different working directory. `tomllib.load` reads the profile from a binary file. The entry point checks that the output cap is a positive integer and the configured text fields are present. `build_request` returns data without making a network call. The CLI passes a fixture passage and an optional question. The `if __name__ == "__main__"` guard runs the CLI only when Python executes the file as the main program.

Run [`ch2_7_project_layout_and_versioning.py`](code/ch2_7_project_layout_and_versioning.py) from `docs/RAG/code` with `.venv/bin/python ch2_7_project_layout_and_versioning.py`.

```python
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
```

```text
{
  "prompt_version": "dispatch-v2",
  "model": "alder-demo-model",
  "max_output_tokens": 60,
  "user_message": "Evidence:\nA-2026 | weekday cutoff: 16:00.\nQuestion:\nWhat is Depot A's weekday cutoff?"
}
```

Review prompts and profiles alongside code in version control. A prompt version label makes a log searchable. A release identifier or immutable artifact identifies the actual contents, which can change even when someone forgets to bump the label. Record both when reproducibility matters. Specify supported Python versions and direct dependencies in project metadata such as `pyproject.toml`. For a deployable application, lock the resolved dependencies, including transitive libraries installed through direct dependencies, or use equivalent pinned artifacts. That allows the notebook and service to run with matching validation and HTTP client behavior. This local example uses the standard library and needs no new packages.

## Try it yourself

Alder changes `max_output_tokens` from 60 to 20 while deploying `dispatch-v2`. A decline in answer quality appears. Which experiment would tell you whether the prompt or the cap caused it?

**Solution.** Compare the old and new prompts with the cap held at 60. Then compare both caps with one prompt held fixed. Use the same questions, authorized passage versions, and model version. Check for incomplete outputs. Changing both factors in one deployment makes their effects hard to distinguish.

The capability to rerun the same entry point makes a fair comparison possible. [Section 2.8](QA-2.8-reproducibility-and-replay.md) records what actually went into a request so the team can explain a particular change.

## Sources

- [The Notebook file format](https://nbformat.readthedocs.io/en/latest/format_description.html). Documents executable cells and notebook outputs.
- [Python 3.13: tomllib](https://docs.python.org/3.13/library/tomllib.html). Documents TOML loading from binary files using the standard library.
- [Python Packaging User Guide: Writing your pyproject.toml](https://packaging.python.org/en/latest/guides/writing-pyproject-toml/). Describes supported interpreter versions and project dependencies.
- [OpenAI API: Version prompts in code](https://developers.openai.com/api/docs/guides/text#version-prompts-in-code). Connects versioned prompts with code review, fixtures, and evaluation.

Verified on: 2026-12-16
