# ChatML goldens

Recorded prompts and parsed answers, plus what each Qwen release's own
template writes, so the driver is checked with no model on hand.

| variant       | `driver_args`                                                     | release               |
|---------------|-------------------------------------------------------------------|-----------------------|
| `chatml`      | `{ format = "qwen35" }`                                           | Qwen 3.5 / 3.6        |
| `interleaved` | `{ format = "qwen35", preserve_thinking = true, tools = "json" }` | Qwen 3.6 27B, 35B-A3B |
| `qwen38`      | `{ format = "qwen38" }`                                           | Qwen 3.8              |
| `next`        | `{ format = "qwen3_next" }`                                       | Qwen3-Next            |

- `render.*.json`: OpenAI chat requests and, per variant, the prompt tokens, whether the cue left a thinking block open, and the stops.
- `parse.*.json`: model outputs in both call syntaxes, tokenized, with the reasoning and calls read from each.
- `release.*.json`: what each Qwen text release's template writes for the same requests.
- `picture.*.json`: the same for user turns that mix text and pictures.
- `nanbeige/`: the same for Nanbeige 4.3, over its own tokenizer.

`src/golden.rs` checks them and lists known differences (`HOST_SPLIT`). Add
render and parse cases from a reviewed driver run.

```sh
QWEN35_TOKENIZER=DIR/tokenizer.json cargo test -p chatml --target x86_64-unknown-linux-gnu -- --include-ignored
```

`DIR` is a `Qwen/Qwen3.5-0.8B` snapshot (`tokenizer.json` sha256
`5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42`).

Nanbeige, from the repo root:

```sh
RELEASE_DIR=DIR uv run --with jinja2 --with tokenizers tests/drivers/release_goldens.py drivers/chatml/tests/golden/nanbeige
RELEASE_DIR=DIR cargo test -p chatml --target x86_64-unknown-linux-gnu -- --include-ignored nanbeige
```

## Known differences

- A release served from an older conversion gets the repository's current template, not its own.
- Call arguments are written as serde_json writes them: integers past 64 bits become floats, and exponents are spelled `1e-7`, `1e16` (`tojson` writes `1e-07`, `1e+16`).
- Nanbeige: a call turn's null text is written as nothing; the template prints `None`.
