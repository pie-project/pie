# LFM goldens

What each release's own `chat_template` writes, at a pinned commit.

| release | repo | `driver_args` |
|---|---|---|
| `lfm2_8b` | `LiquidAI/LFM2-8B-A1B` | `{"format": "lfm2"}` |
| `lfm2p5_24b` | `LiquidAI/LFM2.5-24B-A2B` | `{"format": "lfm25"}` |
| `lfm3_1p7b` | `LiquidAI/LFM3-1.7B` | `{"format": "lfm3"}` |

- `releases.json`: repos, commits and `driver_args`.
- `render.scenario.json`: OpenAI chat requests.
- `render.expected.json`: the rendered text and its tokens.
- `marked.json`: rows whose messages spell a marker, which the release turns into the marker and the driver does not. `GOLDEN_WRITE=1` rewrites it.

`src/golden.rs` checks them, and that a forced call fits the release's tokens:

```sh
RELEASE_DIR=DIR cargo test -p lfm --target x86_64-unknown-linux-gnu -- --include-ignored
RELEASE_DIR=DIR uv run --with jinja2 --with tokenizers tests/drivers/release_goldens.py drivers/lfm   # record
```

## Driver behaviour

- LFM2.5 always thinks. LFM2-8B-A1B has no thinking, and past reasoning is not written.
- LFM2 and LFM2.5 calls are a Python call list between two tokens; text after it is content; an unparsable list is dropped.
- LFM3 call values are read by the tool's schema: a string where it says string, else JSON where it parses.
- LFM3: consecutive results for the same call are written separately (the template joins them).
