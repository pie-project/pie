# Hunyuan goldens

What the release's own `chat_template` writes, at a pinned commit, so the
driver is held to the release and not to what pie served before it.

| release | repo | `driver_args` |
|---|---|---|
| `hy4_preview` | `tencent/Hy4-preview` | none |

- `releases.json`: the repo and its commit, and (`asks`) what its
  template is handed for thinking and for each effort.
- `render.scenario.json`: OpenAI chat requests: the ChatML driver's 28, then
  later, empty and lone system messages, each way of asking for thinking,
  turns whose text is null, results out of order, short, or of no call, a
  conversation that ends on the assistant, tools with `strict` and
  `defer_loading`, a
  message that spells markers.
- `render.expected.json`: for each, the text the release's template renders
  and the tokens its tokenizer encodes that to.

`src/golden.rs` checks all three. The text needs nothing on hand; the tokens
need the release's tokenizer:

    RELEASE_DIR=DIR cargo test -p hunyuan --target x86_64-unknown-linux-gnu -- --include-ignored

To record, from the repo's root:

    RELEASE_DIR=DIR uv run --with jinja2 --with tokenizers tests/drivers/release_goldens.py drivers/hunyuan

No golden covers what a model answers: how calls are read is held by unit
tests, and what a forced call may write by the release's tokens.

## What the driver picks

- Hy4 has two modes, `high` and `no_think`, and its template refuses any
  other effort. The driver writes every effort, low and medium too, as `high`,
  the nearest mode that thinks.
- The cue opens a thinking block unless thinking is off, and a grammar holds
  once it closes.
- The template writes no cue after an assistant's message, and neither does
  the driver.
- A tool whose loading is deferred is not listed, as the template has it.
- A call's values are bare text: the driver reads each by its tool's schema,
  as a string where that says string and else as JSON where it parses.
- The driver serves the language model: a picture is a 400.
