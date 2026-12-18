# Qwen 4 goldens

What the release's own encoder and parser (`encoding_qwen4.py` of
`Qwen/Qwen4-35B-A3B`) make of a fixed set of requests and answers.

- `render.scenario.json`: OpenAI chat requests, recorded as prompt tokens or a refusal.
- `parse.scenario.json`: answers, recorded as reasoning, content and calls.

`src/golden.rs` checks the driver and lists the scenarios known to differ. It
needs the release's `tiktoken.model` with `tokenizer_config.json` beside it:

```sh
QWEN4_TOKENIZER=DIR/tiktoken.model cargo test -p qwen4 --target x86_64-unknown-linux-gnu -- --include-ignored
```
