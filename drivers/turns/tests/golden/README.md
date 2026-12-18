# turns goldens

What each release's own `chat_template` writes, at a pinned commit.

| release | repo | `driver_args` |
|---|---|---|
| `phi4` | `microsoft/phi-4` | `{ format = "phi4" }` |
| `phi4_mini` | `microsoft/Phi-4-mini-instruct` | `{ format = "phi4_mini" }` |
| `falcon_7b_instruct` | `tiiuae/falcon-7b-instruct` | `{ format = "falcon" }` |

- `releases.json`: repos, commits and `driver_args`.
- `render.scenario.json`: OpenAI chat requests.
- `render.expected.json`: the rendered text and its tokens.
- `marked.json`: rows whose messages spell a marker, which the release turns into the marker and the driver does not. `GOLDEN_WRITE=1` rewrites it.

`src/golden.rs` checks them; the tokens need the releases' tokenizers. Record
only from the release's own repo or a mirror known to keep its template.

```sh
RELEASE_DIR=DIR cargo test -p turns --target x86_64-unknown-linux-gnu -- --include-ignored
RELEASE_DIR=DIR uv run --with jinja2 --with tokenizers tests/drivers/release_goldens.py drivers/turns   # record
```

## Driver behaviour

- A base model (`stop` instead of `format`) refuses chat; its completion opens on the tokenizer's `bos` where the model has one.
- `tools` and past calls are refused, except `tools` under `tool_choice: none`.
- Falcon: repeated roles and later system messages are written (the template refuses them).
