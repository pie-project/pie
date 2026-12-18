# MiniMax goldens

What each release's own `chat_template` writes, at a pinned commit.

| release | repo | `driver_args` |
|---|---|---|
| `minimax_m2` | `MiniMaxAI/MiniMax-M2` | `{"format": "m25", "identity": "..."}` |
| `minimax_m2p5` | `MiniMaxAI/MiniMax-M2.5` | `{"format": "m25"}` |
| `minimax_m2p7` | `MiniMaxAI/MiniMax-M2.7` | `{"format": "m27"}` |
| `minimax_m3` | `MiniMaxAI/MiniMax-M3` | `{"format": "m3"}` |
| `minimax_m3p1_flash` | `MiniMaxAI/MiniMax-M3.1-Flash` | `{"format": "m3p1"}` |

`identity` is what the template tells the model it is.

- `releases.json`: repos, commits and `driver_args`.
- `render.scenario.json`: OpenAI chat requests.
- `render.expected.json`: the rendered text and its tokens, or the template's refusal.
- `marked.json`: rows whose messages spell a marker, which the release turns into the marker and the driver does not. `GOLDEN_WRITE=1` rewrites it.

`src/golden.rs` checks them; the tokens need the releases' tokenizers:

```sh
RELEASE_DIR=DIR cargo test -p minimax --target x86_64-unknown-linux-gnu -- --include-ignored
RELEASE_DIR=DIR uv run --with jinja2 --with tokenizers tests/drivers/release_goldens.py drivers/minimax   # record
```

## Driver behaviour

- M2 and M3 drop system messages after the first; M3.1 writes them as `developer` turns.
- Thinking cannot be turned off on M2, M2.5, M2.7 or M3.1-Flash. M3 is told on or off, and decides when unasked.
- M3.1's effort is written only when the request states one.
- M3's cue opens no thinking block unless asked, so a grammar holds from the first token.
- M3: a stray close of a block that never opened is dropped.
- Call values are read by the tool's schema: a string where it says string, else JSON where it parses.
- A picture is a 400.
