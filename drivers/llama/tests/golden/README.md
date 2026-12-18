# Llama goldens

What each release's own `chat_template` writes, at a pinned commit.

| release | repo | `driver_args` |
|---|---|---|
| `llama31_8b` | `RedHatAI/Meta-Llama-3.1-8B-Instruct-FP8` | `{ format = "llama31" }` |
| `llama32_1b` | `RedHatAI/Llama-3.2-1B-Instruct-FP8` | `{ format = "llama32" }` |
| `llama33_70b` | `RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic` | `{ format = "llama31" }` |
| `llama4_scout` | `RedHatAI/Llama-4-Scout-17B-16E-Instruct-FP8-dynamic` | `{ format = "llama4" }` |
| `llama4_maverick` | `RedHatAI/Llama-4-Maverick-17B-128E-Instruct-FP8` | as Scout |

These are mirrors (Meta's repos are gated). `unsloth/Llama-4-Maverick-17B-128E-Instruct`
and `NousResearch/Meta-Llama-3.1-8B-Instruct` do not keep the release's
template; don't record from them.

- `releases.json`: repos, commits and `driver_args`; `dated` is the date handed to the templates.
- `render.scenario.json`: OpenAI chat requests at a fixed time.
- `render.expected.json`: the rendered text and its tokens.
- `marked.json`: rows whose messages spell a marker, which the release turns into the marker and the driver does not. `GOLDEN_WRITE=1` rewrites it.

`src/golden.rs` checks them; the tokens need the releases' tokenizers:

```sh
RELEASE_DIR=DIR cargo test -p llama --target x86_64-unknown-linux-gnu -- --include-ignored
RELEASE_DIR=DIR uv run --with jinja2 --with tokenizers tests/drivers/release_goldens.py drivers/llama   # record
```

## Driver behaviour

- Llama 3 describes tools in the first user turn.
- Llama 3.1, 3.2 and 3.3 write the request's date.
- Llama 3: a past turn of several calls is written joined by `; ` (the template refuses it), and answers are read the same way.
- Llama 4: an empty system message beside tools counts as none.
- Calls go out when the turn ends; an answer that opens like a call is held until then.
