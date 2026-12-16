# MiniMax goldens

What each release's own `chat_template` writes, at a pinned commit, so the
driver is held to the release and not to what pie served before it.

| release | repo | `driver_args` |
|---|---|---|
| `minimax_m2` | `MiniMaxAI/MiniMax-M2` | `{"format": "m2", "identity": "..."}` |
| `minimax_m2p5` | `MiniMaxAI/MiniMax-M2.5` | `{"format": "m2", "identity": "..."}` |
| `minimax_m2p7` | `MiniMaxAI/MiniMax-M2.7` | `{"format": "m2", "identity": "..."}` |
| `minimax_m3` | `MiniMaxAI/MiniMax-M3` | `{"format": "m3", "identity": "..."}` |
| `minimax_m3p1_flash` | `MiniMaxAI/MiniMax-M3.1-Flash` | `{"format": "m3p1", "identity": "..."}` |

`identity` is what the template tells the model it is. MiniMax-M2, M2.5 and
M2.7 write the same for every scenario but for that.

- `releases.json`: the repos, their commits and the `driver_args` of each.
- `render.scenario.json`: OpenAI chat requests: the ChatML driver's 28, then
  a system message past the first, each way of asking for thinking, results
  out of order and results that name no call, null and nested arguments,
  tools with `strict` and `defer_loading`, a message that spells a marker.
- `render.expected.json`: for each, the text the release's template renders
  and the tokens its tokenizer encodes that to, or the template's refusal.
- `marked.json`: the rows whose messages spell a marker. The release makes
  that marker of them and the driver does not: each row names the markers
  and holds the driver's tokens, the release's staying beside them in
  `render.expected.json`. `GOLDEN_WRITE=1` writes it anew.

`src/golden.rs` checks all three. The text needs nothing on hand; the tokens
need the releases' tokenizers:

    RELEASE_DIR=DIR cargo test -p minimax --target x86_64-unknown-linux-gnu -- --include-ignored

To record, from the repo's root:

    RELEASE_DIR=DIR uv run --with jinja2 --with tokenizers tests/drivers/release_goldens.py drivers/minimax

No golden covers what a model answers: how calls are read is held by unit
tests alone.

## What the driver picks

- M2's and M3's templates write no system message past the first, and the
  driver drops it as they do. M3.1's writes it as a `developer` turn.
- **Thinking cannot be turned off on M2, M2.5, M2.7 or M3.1-Flash**: their
  templates have no form for it. M2 always thinks and M3.1 decides for
  itself, so what a request says of thinking does not turn it off. M3 is told which of the two it is asked
  for, and is left to decide where the request does not say.
- M3.1's effort is written only where the request states one.
- M3's cue opens no thinking block unless thinking is asked for, so
  otherwise a grammar holds from the first token.
- M3 answers a cue that says nothing by opening a block or by closing one
  that never opened; the driver drops that close.
- A call's values are bare text: the driver reads each by its tool's schema,
  as a string where that says string and else as JSON where it parses.
- The driver serves the language models: a picture is a 400.
