# Inkling goldens

What each release's own `chat_template` writes, at a pinned commit.

| release | repo | `driver_args` |
|---|---|---|
| `inkling` | `thinkingmachines/Inkling` | `{"format": "inkling"}` |
| `inkling_small` | `thinkingmachines/Inkling-Small` | `{"format": "inkling"}` |
| `inkling_2_mini` | `thinkingmachines/Inkling-2-Mini` | `{"format": "inkling2"}` |

- `releases.json`: repos, commits, `driver_args`, and (`asks`) what the template is handed for "off" and the highest effort.
- `render.scenario.json`: OpenAI chat requests.
- `render.expected.json`: the rendered text and its tokens.
- `marked.json`: rows whose messages spell a marker, which the release turns into the marker and the driver does not. `GOLDEN_WRITE=1` rewrites it.

`src/golden.rs` checks them; the tokens need the releases' tokenizers:

```sh
RELEASE_DIR=DIR cargo test -p inkling --target x86_64-unknown-linux-gnu -- --include-ignored
RELEASE_DIR=DIR uv run --with jinja2 --with tokenizers tests/drivers/release_goldens.py drivers/inkling   # record
```

## Driver behaviour

- A turn of only calls or reasoning gets no text message, even where the content was `""` (the five differing rows are `EMPTY_TEXT` in `src/golden.rs`).
- Inkling 2: no generation prompt; the model opens its own message.
- Effort is a number: 0 when off; 0.2, 0.7, 0.9, 0.99 for low, medium, high, highest; 0.9 by default.
- No prompt opens a thinking block, so a grammar holds from the first token.
- A named tool is called once; `required` may call several.
- A picture is a 400.
