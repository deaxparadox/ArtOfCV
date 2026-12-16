# 1.1 What a language model actually predicts

At 16:05, an Alder support engineer asks a new assistant, “Can Depot A still send my part today?” It replies, “Yes, orders received before 18:00 ship the same day.” The answer sounds like something a colleague would say. The weekday dispatch cutoff is actually 16:00. How did the assistant produce such a specific time without opening the depot handbook?

## From a question to one token at a time

A **large language model (LLM)** is a trained model that can assign scores to possible continuations of an input. In the text-generation models we will use, the basic operation is **next-token prediction**. A **token** is a unit in the model's vocabulary. It might represent a word, part of a word, punctuation, or a sequence of bytes. A **tokenizer** converts input text to token IDs, which are integers identifying those units. The model works with these IDs, while the application displays text decoded from them.

Suppose the model has reached the fragment “Orders received before”. In an illustrative vocabulary, the next candidates could include a token for “ 18” or “ 16”. The model assigns scores based on the input and the answer generated so far. A choice such as “ 18” extends the answer. At the next step, the model sees that choice as part of its input, so a colon or another piece of the time can become a plausible continuation. The candidate pieces here illustrate the steps. They are independent of the actual tokenizer below.

```text
question + answer so far -> scores for the next token
                                      |
                                      v
                         pick a token and append it
                                      |
                                      v
                           score the next step again
```

Generation that feeds each selected token back into the sequence is called **autoregressive generation**. It explains why one early choice can steer the rest of an answer. Once “ 18” is present, later steps can continue a coherent sentence around that value. The score used to choose the next token reflects how well that continuation fits the model's input. It provides no direct measurement of whether the warehouse will accept the shipment.

During **training**, the model adjusts numerical parameters to improve its predictions across examples. During **inference**, the service uses those learned parameters to process a request. If the depot handbook is absent at inference, the model can still draw on patterns learned during training, such as how cutoff policies are usually phrased. That is enough to produce sensible language even when the actual cutoff is missing.

## Inspect a real tokenization

Count the whitespace-separated pieces of “Depot A cutoff: 16:00.” and you get four. Would four be a safe estimate for the model's input budget? To check, use `tiktoken` with the named `cl100k_base` encoding. An **encoding** here is a specific vocabulary and set of rules for turning text into IDs. It uses byte-pair encoding, which builds larger units by merging byte sequences according to a learned ranking.

First, `encoding.encode(text)` produces the IDs. Then the list comprehension calls `decode_single_token_bytes` once per ID to inspect what each token contributes. Displaying bytes keeps spaces visible and also works when a token ends partway through a multi-byte character. The final assertion uses `decode` on the whole sequence to check the round trip. `split()` provides a deliberately different count, based on whitespace alone.

Use Python 3.13 and `tiktoken==0.12.0`. From `docs/RAG/code`, the first run needs network access to download the encoding data. These commands keep package scratch space and the tokenizer cache in the local virtual environment.

```bash
python3.13 -m venv .venv
mkdir -p .venv/work .venv/tokenizer-cache
TMPDIR="$PWD/.venv/work" .venv/bin/python -m pip install --no-cache-dir tiktoken==0.12.0
export TIKTOKEN_CACHE_DIR="$PWD/.venv/tokenizer-cache"
```

Run [`ch1_1_next_token_prediction.py`](code/ch1_1_next_token_prediction.py) from `docs/RAG/code` with `.venv/bin/python ch1_1_next_token_prediction.py`.

```python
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
```

Observed output:

```text
Whitespace pieces: 4
Tokens: 10
IDs: [7996, 354, 362, 45379, 25, 220, 845, 25, 410, 13]
Bytes: [b'Dep', b'ot', b' A', b' cutoff', b':', b' ', b'16', b':', b'00', b'.']
```

Look at the space attached to `b' A'` and the pieces around the colon in the time. The tokenizer can group a leading space with one piece while splitting a familiar expression such as `16:00`. A different encoding can split the same text differently. Counting these IDs measures the plain text shown here. An API request with chat roles and other fields can add further tokens.

## Try it yourself

Before running the example with `"Depot-A cutoff: 16:00."`, predict whether the word count alone can tell you what happened to the token count.

**Solution.** The whitespace split goes from four pieces to three. In the local run, the token count stayed at ten. The tokenizer replaced the piece `b' A'` with `b'-A'`, and the other pieces stayed the same. Inspect the byte pieces to see exactly where the change occurred.

The model can construct a fluent cutoff sentence one piece at a time. [Section 1.2](QA-1.2-parametric-and-retrieved-knowledge.md) asks where the value in that sentence can come from.

## Sources

- [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165), 2020. Describes autoregressive language modeling.
- [tiktoken, release 0.12.0](https://pypi.org/project/tiktoken/0.12.0/), 2025. Documents byte-pair encoding and the tokenizer used in the example.
- [Understanding and counting tokens](https://help.openai.com/en/articles/4936856-understanding-and-counting-tokens). Explains token units and API usage counts.

Verified on: 2026-12-16
