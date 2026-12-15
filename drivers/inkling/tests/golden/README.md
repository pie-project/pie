# Inkling goldens

What each release's own `chat_template` writes, at a pinned commit, so the
driver is held to the release and not to what pie served before it.

| release | repo | `driver_args` |
|---|---|---|
| `inkling` | `thinkingmachines/Inkling` | `{"format": "inkling"}` |
| `inkling_small` | `thinkingmachines/Inkling-Small` | `{"format": "inkling"}` |
| `inkling_2_mini` | `thinkingmachines/Inkling-2-Mini` | `{"format": "inkling2"}` |

- `releases.json`: the repos, their commits, the `driver_args` of each, and
  (`asks`) what its template is handed for "off" and for the highest effort.
- `render.scenario.json`: OpenAI chat requests: the ChatML driver's 28, then
  a later system message, each way of asking for thinking, turns whose text
  is null, results that name their tool or no call, bare tools, a message
  that spells a marker.
- `render.expected.json`: for each, the text the release's template renders
  and the tokens its tokenizer encodes that to.
- `marked.json`: the rows whose messages spell a marker. The release makes
  that marker of them and the driver does not: each row names the markers
  and holds the driver's tokens, the release's staying beside them in
  `render.expected.json`. `GOLDEN_WRITE=1` writes it anew.

`src/golden.rs` checks all three. The text needs nothing on hand; the tokens
need the releases' tokenizers:

    RELEASE_DIR=DIR cargo test -p inkling --target x86_64-unknown-linux-gnu -- --include-ignored

To record, from the repo's root:

    RELEASE_DIR=DIR uv run --with jinja2 --with tokenizers tests/drivers/release_goldens.py drivers/inkling

No golden covers what a model answers: how a turn is read is held by unit
tests, and what a held answer may write by the releases' tokens.

## What the driver picks

- A turn of calls or reasoning alone has no text message. Inkling's and
  Inkling-Small's template writes an empty one where the content is `""` and
  none where it is null, and the request does not tell the two apart. The
  driver writes null's, as the model writes its own turns; the five golden
  rows that differ by it are named in `src/golden.rs` (`EMPTY_TEXT`).
- Inkling 2's template writes no generation prompt, and neither does the
  driver: the model opens its own message, which is read and never shown.
- The effort is a number: 0 with thinking off, 0.2, 0.7, 0.9 and 0.99 for low,
  medium, high and the highest, and 0.9 where the request states none.
- No prompt opens a thinking block, so a grammar holds from the first token.
  The messages around it are held by their markers' ids.
- A named tool is called once; `required` may call several times.
- The driver serves the language models: a picture is a 400.
