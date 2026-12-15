# Qwen 4 goldens

What the release's own encoder and parser (`encoding_qwen4.py` of
`Qwen/Qwen4-35B-A3B`, at the revision `harness/record.py` names) make of:

- `render.scenario.json`: OpenAI chat requests (the ChatML driver's, and
  each reasoning effort, what Qwen 4 refuses, results out of order and
  results that name no call, arguments in every shape a client sends, text
  that spells a control token) as prompt tokens, or a refusal;
- `parse.scenario.json`: answers as reasoning, content and calls.

`src/golden.rs` holds the driver to them, and lists the scenarios known to
differ. They need the release's `tiktoken.model` with its
`tokenizer_config.json` beside it:

    QWEN4_TOKENIZER=DIR/tiktoken.model cargo test -p qwen4 --target x86_64-unknown-linux-gnu -- --include-ignored

Recording reads both from the Hub:

    pip install tiktoken
    python3 harness/record.py
