# LFM goldens

What each release's own `chat_template` writes, at a pinned commit, so the
driver is held to the release and not to what pie served before it.

| release | repo | `driver_args` |
|---|---|---|
| `lfm2_8b` | `LiquidAI/LFM2-8B-A1B` | `{"format": "lfm2"}` |
| `lfm2p5_24b` | `LiquidAI/LFM2.5-24B-A2B` | `{"format": "lfm25"}` |
| `lfm3_1p7b` | `LiquidAI/LFM3-1.7B` | `{"format": "lfm3"}` |

Each release has a form of its own.

- `releases.json`: the repos, their commits and the `driver_args` of each.
- `render.scenario.json`: OpenAI chat requests: the ChatML driver's 28, then
  the Nemotron driver's, tools whose loading is deferred, and a result that
  wraps itself.
- `render.expected.json`: for each, the text the release's template renders
  and the tokens its tokenizer encodes that to.
- `marked.json`: the rows whose messages spell a marker. The release makes
  that marker of them and the driver does not: each row names the markers
  and holds the driver's tokens, the release's staying beside them in
  `render.expected.json`. `GOLDEN_WRITE=1` writes it anew.

`src/golden.rs` checks all three, and that a forced call is allowed in the
release's own tokens. The text needs nothing on hand; the tokens need the
releases' tokenizers:

    RELEASE_DIR=DIR cargo test -p lfm --target x86_64-unknown-linux-gnu -- --include-ignored

To record, from the repo's root:

    RELEASE_DIR=DIR uv run --with jinja2 --with tokenizers tests/drivers/release_goldens.py drivers/lfm

No golden covers what a model answers: how calls are read is held by unit
tests alone.

## What the driver picks

- **Thinking cannot be turned off on LFM2.5**: its cue always opens the block.
  LFM2-8B-A1B has none, and past reasoning is not written to it.
- LFM2's and LFM2.5's calls are a list of Python calls between two tokens, and
  text may follow them: it is content. A list that does not parse is dropped.
- LFM3's calls are XML whose values are bare text: the driver reads each by its
  tool's schema, as a string where that says string and else as JSON where it
  parses.
- LFM3's template joins results in a row that name the same call into one; the
  driver writes each on its own.
