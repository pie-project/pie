# MiMo goldens

What each release's own `chat_template` writes, at a pinned commit.

| release | repo | `driver_args` |
|---|---|---|
| `mimo_v26_flash_rl` | `XiaomiMiMo/MiMo-V2.6-Flash-RL` | none |
| `mimo_v26_pro_rl` | `XiaomiMiMo/MiMo-V2.6-Pro-RL` | none |
| `mimo_v26_flash_mopd` | `XiaomiMiMo/MiMo-V2.6-Flash-MOPD` | none |
| `mimo_v26_pro_mopd` | `XiaomiMiMo/MiMo-V2.6-Pro-MOPD` | none |

The base `MiMo-V2.6-Flash` and `-Pro` repos are not readable; that they match
these four is assumed.

- `releases.json`: repos, commits and `driver_args`.
- `render.scenario.json`: OpenAI chat requests.
- `render.expected.json`: the rendered text and its tokens.
- `marked.json`: rows whose messages spell a marker, which the release turns into the marker and the driver does not. `GOLDEN_WRITE=1` rewrites it.

`src/golden.rs` checks them, and that a forced call fits the release's tokens:

```sh
RELEASE_DIR=DIR cargo test -p mimo --target x86_64-unknown-linux-gnu -- --include-ignored
RELEASE_DIR=DIR uv run --with jinja2 --with tokenizers tests/drivers/release_goldens.py drivers/mimo   # record
```

## Driver behaviour

- The cue opens no thinking block, so a grammar holds from the first token.
- Call values are read by the tool's schema: a string where it says string, else JSON where it parses.
- Pictures, audio and video are not served; a picture is a 400.
