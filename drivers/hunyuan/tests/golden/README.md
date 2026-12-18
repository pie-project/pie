# Hunyuan goldens

What the release's own `chat_template` writes, at a pinned commit.

| release | repo | `driver_args` |
|---|---|---|
| `hy4_preview` | `tencent/Hy4-preview` | none |

- `releases.json`: repo, commit, and (`asks`) what the template is handed for thinking and each effort.
- `render.scenario.json`: OpenAI chat requests.
- `render.expected.json`: the rendered text and its tokens.

`src/golden.rs` checks them; the tokens need the release's tokenizer:

```sh
RELEASE_DIR=DIR cargo test -p hunyuan --target x86_64-unknown-linux-gnu -- --include-ignored
RELEASE_DIR=DIR uv run --with jinja2 --with tokenizers tests/drivers/release_goldens.py drivers/hunyuan   # record
```

## Driver behaviour

- Every effort that thinks is written as `high` (Hy4 has only `high` and `no_think`).
- The cue opens a thinking block unless thinking is off; a grammar holds once it closes.
- No cue after an assistant message.
- A tool with deferred loading is not listed.
- Call values are read by the tool's schema: a string where it says string, else JSON where it parses.
- A picture is a 400.
