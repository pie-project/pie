# Harmony goldens

What gpt-oss's own `chat_template` writes, at a pinned commit.

| release | repo | `driver_args` |
|---|---|---|
| `gpt_oss_20b` | `openai/gpt-oss-20b` | none |
| `gpt_oss_120b` | `openai/gpt-oss-120b` | none |

- `releases.json`: repos and commits.
- `render.scenario.json`: OpenAI chat requests.
- `render.expected.json`: the rendered text and its tokens, or the template's refusal.
- `calls.json`: hand-written messages with several calls, where the driver departs from the template.

`src/golden.rs` checks them, and that a held answer fits the release's tokens:

```sh
RELEASE_DIR=DIR cargo test -p harmony --target x86_64-unknown-linux-gnu -- --include-ignored
RELEASE_DIR=DIR uv run --with jinja2 --with tokenizers tests/drivers/release_goldens.py drivers/harmony   # record
```

## Driver behaviour

- An assistant message with reasoning, text and a call is accepted: reasoning as analysis, text as commentary.
- A tool with no description gets no comment line.
- Thinking cannot be turned off; default effort is `medium`, and `xhigh` is written `high`.
- Every call in a message is written, and each result goes under its own call's name (the template keeps only the first call).
- System messages after the first are dropped.
- A commentary message to no recipient is content.
- A forced call or JSON `response_format` allows one analysis message, then the call or final message.
