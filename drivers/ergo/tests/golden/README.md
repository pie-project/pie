# Ergo goldens

What the release's own `chat_template` writes, at a pinned commit.

| release | repo | `driver_args` |
|---|---|---|
| `ergo` | `Amazon-FMR/Ergo` | none |

- `releases.json`: repo and commit.
- `render.scenario.json`: OpenAI chat requests.
- `render.expected.json`: the rendered text and its tokens.

`src/golden.rs` checks them; the tokens need the release's tokenizer:

```sh
RELEASE_DIR=DIR cargo test -p ergo --target x86_64-unknown-linux-gnu -- --include-ignored
RELEASE_DIR=DIR uv run --with jinja2 --with tokenizers tests/drivers/release_goldens.py drivers/ergo   # record
```

## Driver behaviour

- The cue opens a thinking block unless thinking is off; a grammar holds once it closes. Effort is ignored.
- A forced call holds the special tokens `<ctrl3>` and `<ctrl4>` by id.
- A picture is a 400.
