# GLM goldens

What each release's own `chat_template` writes, at a pinned commit, so the
driver is held to the release and not to what pie served before it.

| release | repo | `driver_args` |
|---|---|---|
| `glm_4p5` | `zai-org/GLM-4.5` | `{"format": "glm45"}` |
| `glm_4p5_air` | `zai-org/GLM-4.5-Air` | `{"format": "glm45"}` |
| `glm_4p6` | `zai-org/GLM-4.6` | `{"format": "glm45"}` |
| `glm_4p7` | `zai-org/GLM-4.7` | `{"format": "glm47"}` |
| `glm_5` | `zai-org/GLM-5` | `{"format": "glm47"}` |
| `glm_5p1` | `zai-org/GLM-5.1` | `{"format": "glm51"}` |
| `glm_5p3` | `zai-org/GLM-5.3` | `{"format": "glm53"}` |
| `glm_5p3_flash` | `zai-org/GLM-5.3-Flash` | `{"format": "glm53", "vision": true}` |

GLM-4.5, 4.5-Air and 4.6 ship one template; 4.7's and 5's write the same for
every scenario, and so do 5.3's and 5.3-Flash's, which part over pictures
alone.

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

    RELEASE_DIR=DIR cargo test -p glm --target x86_64-unknown-linux-gnu -- --include-ignored

To record, from the repo's root:

    RELEASE_DIR=DIR uv run --with jinja2 --with tokenizers tests/drivers/release_goldens.py drivers/glm

No golden covers what a model answers: how calls are read is held by unit
tests alone.

## What the driver picks

- The request's efforts are four and GLM-5.3's are three: `low` and `high`
  are written as such, and any other as `Max`, as the template does.
- **Thinking cannot be turned off on GLM-5.3 or 5.3-Flash**: their template
  has no form for it, so a request for none is answered with thinking.
- GLM-5.3-Flash's pictures stand where the client put them, in a user's, a
  system's or a tool's message, the host spelling each one's tokens. GLM-5.3
  reads the template's words in a picture's place, and the releases before
  it refuse one. An assistant message's is refused by all of them.
- GLM-4.5's cue opens no thinking block (the model does), so a grammar there
  holds from the first token, and a forced call has no reasoning before it.
- A call's values are bare text: the driver reads each by its tool's schema,
  as a string where that says string and else as JSON where it parses.
- `clear_thinking` is the template's default; a request cannot set it.
