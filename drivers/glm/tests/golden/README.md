# GLM goldens

What each release's own `chat_template` writes, at a pinned commit.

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

- `releases.json`: repos, commits and `driver_args`.
- `render.scenario.json`: OpenAI chat requests.
- `render.expected.json`: the rendered text and its tokens, or the template's refusal.
- `marked.json`: rows whose messages spell a marker, which the release turns into the marker and the driver does not. `GOLDEN_WRITE=1` rewrites it.

`src/golden.rs` checks them; the tokens need the releases' tokenizers:

```sh
RELEASE_DIR=DIR cargo test -p glm --target x86_64-unknown-linux-gnu -- --include-ignored
RELEASE_DIR=DIR uv run --with jinja2 --with tokenizers tests/drivers/release_goldens.py drivers/glm   # record
```

## Driver behaviour

- GLM-5.3 effort: `low` and `high` as given, anything else as `Max`.
- Thinking cannot be turned off on GLM-5.3 or 5.3-Flash.
- GLM-5.3-Flash takes pictures in user, system and tool messages; GLM-5.3 writes placeholder text; earlier releases refuse them. Pictures in assistant messages are refused.
- GLM-4.5's cue opens no thinking block, so a grammar holds from the first token.
- Call values are read by the tool's schema: a string where it says string, else JSON where it parses.
- `clear_thinking` is the template's default and cannot be set.
