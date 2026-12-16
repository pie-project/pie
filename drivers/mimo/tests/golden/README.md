# MiMo goldens

What each release's own `chat_template` writes, at a pinned commit, so the
driver is held to the release and not to what pie served before it.

| release | repo | `driver_args` |
|---|---|---|
| `mimo_v26_flash_rl` | `XiaomiMiMo/MiMo-V2.6-Flash-RL` | none |
| `mimo_v26_pro_rl` | `XiaomiMiMo/MiMo-V2.6-Pro-RL` | none |
| `mimo_v26_flash_mopd` | `XiaomiMiMo/MiMo-V2.6-Flash-MOPD` | none |
| `mimo_v26_pro_mopd` | `XiaomiMiMo/MiMo-V2.6-Pro-MOPD` | none |

**The base repos are unread.** `XiaomiMiMo/MiMo-V2.6-Flash` and `-Pro` answer
401, so the driver is held to the public `-RL` and `-MOPD` releases of the same
models. The four write the same for every scenario; that the base repos do too
is an assumption until they can be read.

- `releases.json`: the repos, their commits and the `driver_args` of each.
- `render.scenario.json`: OpenAI chat requests: the ChatML driver's 28, then
  the Nemotron driver's, and tools whose loading is deferred.
- `render.expected.json`: for each, the text the release's template renders
  and the tokens its tokenizer encodes that to.
- `marked.json`: the rows whose messages spell a marker. The release makes
  that marker of them and the driver does not: each row names the markers
  and holds the driver's tokens, the release's staying beside them in
  `render.expected.json`. `GOLDEN_WRITE=1` writes it anew.

`src/golden.rs` checks all three, and that a forced call is allowed in the
release's own tokens. The text needs nothing on hand; the tokens need the
releases' tokenizers:

    RELEASE_DIR=DIR cargo test -p mimo --target x86_64-unknown-linux-gnu -- --include-ignored

To record, from the repo's root:

    RELEASE_DIR=DIR uv run --with jinja2 --with tokenizers tests/drivers/release_goldens.py drivers/mimo

No golden covers what a model answers: how calls are read is held by unit
tests alone.

## What the driver picks

- The cue opens no thinking block (the model does), so a grammar holds from the
  first token, and a forced call has no reasoning before it.
- A call's values are bare text: the driver reads each by its tool's schema,
  as a string where that says string and else as JSON where it parses.
- The template has a form for pictures, audio and video; none is served, and a
  picture is a 400.
