# Harmony goldens

What gpt-oss's own `chat_template` writes, at a pinned commit, so the driver
is held to the release and not to what pie served before it.

| release | repo | `driver_args` |
|---|---|---|
| `gpt_oss_20b` | `openai/gpt-oss-20b` | none |
| `gpt_oss_120b` | `openai/gpt-oss-120b` | none |

Both ship one template and one tokenizer.

- `releases.json`: the repos and their commits.
- `render.scenario.json`: OpenAI chat requests: the ChatML driver's 28, then
  a date, results that follow no call, an answer that spells a channel, and
  a tool for every form of schema the template writes. `thinking` repeats
  `reasoning_content`: the first is what this template reads, the second what
  the API does.
- `render.expected.json`: for each, the text the release's template renders
  and the tokens its tokenizer encodes that to, or the template's refusal.

- `calls.json`: the driver's own, written by hand: messages of several calls,
  where it departs from the template (below).

`src/golden.rs` checks all four, and that a held answer is allowed in the
release's own tokens. The text needs nothing on hand; the tokens need the
releases' tokenizers:

    RELEASE_DIR=DIR cargo test -p harmony --target x86_64-unknown-linux-gnu -- --include-ignored

To record, from the repo's root:

    RELEASE_DIR=DIR uv run --with jinja2 --with tokenizers tests/drivers/release_goldens.py drivers/harmony

No golden covers what a model answers: how messages are read is held by unit
tests alone.

## What the driver picks

- The template refuses an assistant message with reasoning, text and a call.
  The driver answers with such messages, so it takes them back: the
  reasoning as analysis, then the text as commentary.
- A tool with no description gets no comment line; the template fails on one.
- **Thinking cannot be turned off**: the template has no form for it, so a
  request for none is answered with thinking, at `medium` as the template
  writes it. The release has three efforts, and `xhigh` is written `high`.
- **Several calls in one message are all written**, in order, each as the
  template writes one, and a result goes under the name of the call it
  answers (by its id, else by its place). This departs from the template: it
  writes the first call alone and drops the rest, which leaves their results
  under the first one's name.
- The template writes the first system message alone, and so does the driver:
  **a later system message is dropped**.
- A commentary message to nobody is content: what the model says to the user
  ahead of a call.
- A forced call, or a JSON `response_format`, holds the answer from its
  header on: the model may think first (one analysis message), then makes the
  call or writes the final message. A forced answer is one call, because
  `<|call|>` ends the turn.
