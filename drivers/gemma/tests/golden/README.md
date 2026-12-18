# Gemma goldens

What each release's own `chat_template` writes, at a pinned commit.

| release | repo | `driver_args` |
|---|---|---|
| `gemma2_2b`, `gemma2_9b`, `gemma2_27b` | `unsloth/gemma-2-{2b,9b,27b}-it` | `{ format = "gemma2" }` |
| `gemma3_1b`, `gemma3_4b`, `gemma3_12b`, `gemma3_27b` | `unsloth/gemma-3-{1b,4b,12b,27b}-it` | `{ format = "gemma3" }` |
| `gemma4_e2b`, `gemma4_e4b` | `google/gemma-4-{E2B,E4B}-it` | `{ format = "gemma4_e" }` |
| `gemma4_12b`, `gemma4_26b_a4b`, `gemma4_31b` | `google/gemma-4-{12B,26B-A4B,31B}-it` | `{ format = "gemma4" }` |

Gemma 2 and 3 are read from mirrors (Google's repos are gated).

- `releases.json`: repos, commits and `driver_args`.
- `render.scenario.json`: OpenAI chat requests.
- `render.expected.json`: the rendered text and its tokens, or the template's refusal.
- `marked.json`: rows whose messages spell a marker, which the release turns into the marker and the driver does not. `GOLDEN_WRITE=1` rewrites it.

`src/golden.rs` checks them; the tokens need the releases' tokenizers:

```sh
RELEASE_DIR=DIR cargo test -p gemma --target x86_64-unknown-linux-gnu -- --include-ignored
RELEASE_DIR=DIR uv run --with jinja2 --with tokenizers tests/drivers/release_goldens.py drivers/gemma   # record
```

## Driver behaviour

- Gemma 4 also stops on `<|tool_response>`, as its `generation_config.json` does.
- Gemma 2 refuses a system message; Gemma 2 and 3 refuse non-alternating roles (400).
- Gemma 2 and 3: tools and past calls are refused unless `tool_choice` is `none`.
- Gemma 4 thinks only when a request gives a `reasoning_effort`; the level does not matter.
- Gemma 4 with thinking: a forced call or JSON `response_format` holds from the first token; after a tool result the grammar waits for the thought to close.
- A result that follows no call is dropped.
- Gemma 3: every part of a multi-part system message is written (the template keeps the first).
- Past thoughts are written only after the last user message, unless `chat_template_kwargs.preserve_thinking` is set.
