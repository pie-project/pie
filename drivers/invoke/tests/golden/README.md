# Invoke goldens

What each release's own chat format writes, at a pinned commit, so the driver
is held to the release and not to what pie served before it.

| release | repo | `driver_args` |
|---|---|---|
| `dots3_note_prev` | `dots-studio/dots3-note-prev` | `{"format": "dots"}` |
| `ernie_55_flash` | `baidu/ERNIE-5.5-Flash-Preview` | `{"format": "ernie"}` |
| `gigachat4_37b` | `ai-sage/GigaChat4-37B-A4B` | `{"format": "gigachat"}` |
| `gigachat4_708b` | `ai-sage/GigaChat4-708B-A41B` | `{"format": "gigachat"}` |
| `minicpm5_15b` | `openbmb/MiniCPM5-15B-A2.5B` | `{"format": "minicpm"}` |

- `releases.json`: the repos, their commits, the `driver_args` of each, and
  (`asks`) what its format is handed for thinking and effort where it has
  names of its own. ERNIE has no Jinja template: its `encoder` is the
  release's Python file, run isolated.
- `render.scenario.json`: OpenAI chat requests: the ChatML driver's 28, then
  later, empty and lone system messages, each way of asking for thinking,
  turns whose text is null, results out of order, short, or of no call,
  reasoning inside the text, a conversation that ends on the assistant, tools
  whose schemas hold everything GigaChat's TypeScript writes, a message that
  spells markers.
- `render.expected.json`: for each, the text the release renders and the
  tokens its tokenizer encodes that to, or the release's refusal.
- `marked.json`: the rows whose messages spell a marker. The release makes
  that marker of them and the driver does not: each row names the markers
  and holds the driver's tokens, the release's staying beside them in
  `render.expected.json`. `GOLDEN_WRITE=1` writes it anew.

`src/golden.rs` checks all three. The text needs nothing on hand; the tokens
need the releases' tokenizers:

    RELEASE_DIR=DIR cargo test -p invoke --target x86_64-unknown-linux-gnu -- --include-ignored

To record, from the repo's root:

    RELEASE_DIR=DIR uv run --with jinja2 --with tokenizers tests/drivers/release_goldens.py drivers/invoke

No golden covers what a model answers: how calls are read is held by unit
tests, and what a forced call may write by the releases' tokens.

## What the driver picks

- dots3's cue opens no thinking block, so a grammar holds from the first
  token. The others' cues open one unless thinking is off, and a grammar
  holds once it closes.
- ERNIE knows the efforts low, medium and high: a higher one is written as
  high. The other three have no effort to write.
- ERNIE's own tokenizer never reads a marker out of a message's text. The
  driver marks such text as data, but pie's encoder does not tell the two
  apart yet: a message that spells a marker becomes it, for every driver.
- GigaChat's template writes no cue after an assistant's message, or where a
  system message is all there is, and neither does the driver.
- GigaChat's results answer its calls one by one, by id, and a turn of calls
  without them is refused, as its template refuses them. Where no result has
  an id they answer in order. The template allows that only where the calls
  have none either, which a request does not tell: it gives such a call an
  id of its own.
- The template's `few_shot_examples` of a tool are refused: the driver does
  not write them.
- MiniCPM5's `<function`, `<param`, `</param>` and `</function>` are special
  tokens, which no grammar's mask allows: a forced call holds them by id.
- A call's values are bare text: the driver reads each by its tool's schema,
  as a string where that says string and else as JSON where it parses.
  GigaChat's say which they are.
- The driver serves the language models: a picture is a 400.
