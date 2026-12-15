# Ergo goldens

What the release's own `chat_template` writes, at a pinned commit, so the
driver is held to the release and not to what pie served before it.

| release | repo | `driver_args` |
|---|---|---|
| `ergo` | `Amazon-FMR/Ergo` | none |

- `releases.json`: the repo and its commit.
- `render.scenario.json`: OpenAI chat requests: the ChatML driver's 28, then
  later, empty and lone system messages, each way of asking for thinking,
  turns whose text is null, results out of order, short, or of no call, a
  conversation that ends on the assistant, tools whose schemas state
  no type or no properties, tools ahead of a later system message, a
  message that spells markers.
- `render.expected.json`: for each, the text the release's template renders
  and the tokens its tokenizer encodes that to.

`src/golden.rs` checks all three. The text needs nothing on hand; the tokens
need the release's tokenizer:

    RELEASE_DIR=DIR cargo test -p ergo --target x86_64-unknown-linux-gnu -- --include-ignored

To record, from the repo's root:

    RELEASE_DIR=DIR uv run --with jinja2 --with tokenizers tests/drivers/release_goldens.py drivers/ergo

No golden covers what a model answers: how calls are read is held by unit
tests, and what a forced call may write by the release's tokens.

## What the driver picks

- The cue opens a thinking block unless thinking is off, and a grammar holds
  once it closes. The template knows no effort: one asks for thinking.
- `<ctrl3>` and `<ctrl4>`, the tokens around a call, are special, which no
  grammar's mask allows: a forced call holds them by id.
- The driver serves the language model: a picture is a 400.
