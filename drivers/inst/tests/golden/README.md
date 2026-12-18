# [INST] goldens

What each release's own `chat_template` writes, at a pinned commit.

| release | repo | `format` |
|---|---|---|
| `llama2_7b_chat` | `RedHatAI/Llama-2-7b-chat-hf-FP8` | `sys` |
| `mistral_7b_v0p1` | `mistralai/Mistral-7B-Instruct-v0.1` | `v1` |
| `mixtral_8x7b` | `mistralai/Mixtral-8x7B-Instruct-v0.1` | `v1` |
| `mistral_7b_v0p3` | `mistralai/Mistral-7B-Instruct-v0.3` | `v3` |
| `mixtral_8x22b` | `mistralai/Mixtral-8x22B-Instruct-v0.1` | `v3` |
| `ministral_8b` | `mistralai/Ministral-8B-Instruct-2410` | `v3_tight` |
| `mistral_small_3p1_24b` | `mistralai/Mistral-Small-3.1-24B-Instruct-2503` | `mistral_small_3p1` |
| `devstral_small_24b` | `unsloth/Devstral-Small-2505` | `devstral` |

Llama 2 and Devstral are read from mirrors. Devstral's template writes no
tools, and neither does the driver.

- `releases.json`: repos, commits, `driver_args`, and the default system messages.
- `render.scenario.json`: OpenAI chat requests at a fixed time.
- `render.expected.json`: the rendered text and its tokens.
- `marked.json`: rows whose messages spell a marker, which the release turns into the marker and the driver does not. `GOLDEN_WRITE=1` rewrites it.

`src/golden.rs` checks them; the tokens need the releases' tokenizers:

```sh
RELEASE_DIR=DIR cargo test -p inst --target x86_64-unknown-linux-gnu -- --include-ignored
RELEASE_DIR=DIR uv run --with jinja2 --with tokenizers tests/drivers/release_goldens.py drivers/inst   # record
```

## Driver behaviour

- `default_system` is used when a request has no system message; `{today}` and `{yesterday}` are UTC dates. `""` gives none. Mistral Small and Devstral open on theirs.
- Tools and results are written as the release does, or refused by name.
- Kept from the templates: v3 writes the system message only in a final user turn; v3 writes tool descriptions and results unescaped; v3 drops the text of a past turn that made calls.
- Consecutive messages of one role are joined by a blank line in every format (only v1 and v7 templates allow them).
- Leading system messages are joined in every format but v7; `sys` and v3 refuse a later one.
- Call ids are rewritten to nine alphanumerics, stable per id, in the prompt only.
