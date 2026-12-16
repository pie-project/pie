# ChatML goldens

What the host did for each ChatML template `models/lib/qwen35.poem` states,
recorded so the driver can be held to it, variant by variant, with no
model on hand:

| variant       | `driver_args`                                          | release                  |
|---------------|--------------------------------------------------------|--------------------------|
| `chatml`      | `{ format = "qwen35" }`                                | Qwen 3.5 / 3.6           |
| `interleaved` | `{ format = "qwen35", preserve_thinking = true, tools = "json" }` | Qwen 3.6 27B, 35B-A3B |
| `qwen38`      | `{ format = "qwen38" }`                                | Qwen 3.8                 |
| `next`        | `{ format = "qwen3_next" }`                            | Qwen3-Next               |

- `render.*.json`: OpenAI chat requests (system messages empty, padded and
  several, reasoning in history inline and as `reasoning_content`, thinking
  off, each reasoning effort, tools with and without a system message, tool
  rounds with and without text and reasoning, two calls and two results, an
  earlier tool loop before a new query, nested arguments, unicode) and, for
  each variant, the prompt tokens compat's prompt built over the host's
  template, whether the cue left a thinking block open, and the stops.
- `parse.*.json`: model outputs in both call syntaxes (plain, thinking then
  text, one call, text then a call, two calls, unicode; for Hermes also an
  argument that spells `</tool_call>` and nested arguments), tokenized, and
  the reasoning and calls the host's own decoders read from each.

`src/golden.rs` checks the driver against them: every prompt's text, its
tokens those of the text encoded whole, as a release encodes it (the host
encoded a turn in pieces, and split a newline from its neighbour in the four
recordings `HOST_SPLIT` names), and every call exactly (reasoning compared trimmed: the host's
decoder keeps the block's newlines). Both need the tokenizer the goldens
were recorded with, so they are `#[ignore]`d:

    QWEN35_TOKENIZER=DIR/tokenizer.json cargo test -p chatml --target x86_64-unknown-linux-gnu -- --include-ignored

`DIR` is a `Qwen/Qwen3.5-0.8B` snapshot (sha256 of its `tokenizer.json`:
`5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42`). The
Qwen 3.8 and Qwen3-Next releases have tokenizers of their own; the
template's text is the same over any of them, and these goldens hold that
text to the host's over one.

## Recording

`harness/` compiles compat's `prompt.rs` as it is (the repo's compat crates
are never touched), its host boundary served by the host's own
`chat_template::chatml::ChatMLInstruct` with each variant's knobs as
`lib/qwen35.poem` states them (`harness/inferlet`, as the runtime's host
functions call it), and records both sets:

    cd harness
    cargo run --target x86_64-unknown-linux-gnu -- DIR/tokenizer.json ..

## Releases

`release.expected.json` is what each Qwen text release's own chat template
writes for the same requests and for those of `release.scenario.json` (a call's
arguments as a client sends them, compact, which the host wrote as they came and
a release's template writes again; texts and results with newlines around them), read from its public repository and rendered by
`harness/releases.py` (which names every repository and the knobs its programs
state). `src/golden.rs` holds the driver to it, and lists where the two are
known to differ. It compares the tokens of the text over Qwen3.5's tokenizer,
not each release's own.

`picture.*.json` is the same for user turns that mix texts and pictures, over
the releases that read pictures.

    pip install jinja2
    python3 harness/releases.py

An older conversion of a release may ship the template its repository had
then: mlx-community's 4-bit Qwen3-Coder-30B has no `# Tools` heading ahead of
its tools. It is served the repository's current template, which the goldens
hold, not its own.

A number in a call's arguments is written as serde_json writes it. An integer
of 64 bits, signed or not, keeps its digits (`compact_args`). Two kinds differ
from a release's `tojson`, in every driver that writes arguments again: a
longer integer becomes a float (Python keeps its digits), and a float written
with an exponent is spelled otherwise (`1e-7` for `1e-07`, `1e16` for
`1e+16`). serde_json's `arbitrary_precision` keeps the first but also leaves
`1.50` and `1E5` as they came, which `tojson` writes `1.5` and `100000.0`.

`nanbeige/` is the same for Nanbeige 4.3, at a pinned commit and over its own
tokenizer, with rows of its own past the 28: a later system message (its
template refuses one, and so does the driver), the trimming it does of an
assistant's turn alone, results out of order, reasoning inside the text. Its
template prints a call turn's null text as the word `None`; the driver writes
none, the one row where the two differ. The
shared tool records it, from the repo's root:

    RELEASE_DIR=DIR uv run --with jinja2 --with tokenizers tests/drivers/release_goldens.py drivers/chatml/tests/golden/nanbeige
    RELEASE_DIR=DIR cargo test -p chatml --target x86_64-unknown-linux-gnu -- --include-ignored nanbeige
