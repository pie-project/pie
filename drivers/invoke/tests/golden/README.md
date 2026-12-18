# Invoke goldens

What each release's own chat format writes, at a pinned commit.

| release | repo | `driver_args` |
|---|---|---|
| `dots3_note_prev` | `dots-studio/dots3-note-prev` | `{"format": "dots"}` |
| `ernie_55_flash` | `baidu/ERNIE-5.5-Flash-Preview` | `{"format": "ernie"}` |
| `gigachat4_37b` | `ai-sage/GigaChat4-37B-A4B` | `{"format": "gigachat"}` |
| `gigachat4_708b` | `ai-sage/GigaChat4-708B-A41B` | `{"format": "gigachat"}` |
| `minicpm5_15b` | `openbmb/MiniCPM5-15B-A2.5B` | `{"format": "minicpm"}` |

- `releases.json`: repos, commits, `driver_args`, and (`asks`) what the format is handed for thinking and effort. ERNIE's `encoder` is the release's Python file.
- `render.scenario.json`: OpenAI chat requests.
- `render.expected.json`: the rendered text and its tokens, or the release's refusal.
- `marked.json`: rows whose messages spell a marker, which the release turns into the marker and the driver does not. `GOLDEN_WRITE=1` rewrites it.

`src/golden.rs` checks them; the tokens need the releases' tokenizers:

```sh
RELEASE_DIR=DIR cargo test -p invoke --target x86_64-unknown-linux-gnu -- --include-ignored
RELEASE_DIR=DIR uv run --with jinja2 --with tokenizers tests/drivers/release_goldens.py drivers/invoke   # record
```

## Driver behaviour

- dots3's cue opens no thinking block; the others open one unless thinking is off.
- ERNIE takes low, medium and high; higher is written as high. The others have no effort.
- A message that spells a marker becomes the marker (ERNIE's own tokenizer keeps it as text).
- GigaChat: no cue after an assistant message or a lone system message.
- GigaChat: results answer calls by id, in order when none has an id; calls without results are refused.
- A tool's `few_shot_examples` are refused.
- MiniCPM5: a forced call holds its special call tokens by id.
- Call values are read by the tool's schema: a string where it says string, else JSON where it parses. GigaChat's state their type.
- A picture is a 400.
