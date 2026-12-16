# Nemotron goldens

What each release's own `chat_template` writes, at a pinned commit, so the
driver is held to the release and not to what pie served before it.

| release | repo | `driver_args` |
|---|---|---|
| `nemotron3_super` | `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16` | `{"format": "super"}` |
| `nemotron3_super_nvfp4` | `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4` | `{"format": "super"}` |
| `nemotron3_ultra` | `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16` | `{"format": "ultra"}` |
| `nemotron3_nano` | `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` | `{"format": "nano"}` |
| `nemotron3_nano_nvfp4` | `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4` | `{"format": "nano"}` |
| `nemotron3_nano_4b` | `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` | `{"format": "nano"}` |

Super and the Nanos write the same for every scenario. Ultra's parts over how a
past turn's reasoning closes, and over the space ahead of a past call.

- `releases.json`: the repos, their commits and the `driver_args` of each.
- `render.scenario.json`: OpenAI chat requests: the ChatML driver's 28, then
  a tool for every form of schema, tools with other keys, a system message past
  the first, and calls on both sides of the last user's message.
- `render.expected.json`: for each, the text the release's template renders
  and the tokens its tokenizer encodes that to.

`src/golden.rs` checks all three, and that a forced call is allowed in the
release's own tokens. The text needs nothing on hand; the tokens need the
releases' tokenizers:

    RELEASE_DIR=DIR cargo test -p nemotron --target x86_64-unknown-linux-gnu -- --include-ignored

To record, from the repo's root:

    RELEASE_DIR=DIR uv run --with jinja2 --with tokenizers tests/drivers/release_goldens.py drivers/nemotron

No golden covers what a model answers: how calls are read is held by unit
tests alone.

## What the driver picks

- A request's effort sets the switch its release has: on Super, `low` sets
  `low_effort`; on Ultra, `medium`, and `low` as the nearest, set
  `medium_effort`. Any other, or none, is the template's default. **The Nanos
  have no switch, and ignore an effort.** `releases.json` states each switch
  under `efforts`, for the recorder.
- A call's values are bare text: the driver reads each by its tool's schema,
  `True`, `False` and `None` among them, since the template writes past calls
  so; what the schema does not name is JSON where it parses, else a string.
- A conversation that opens on a tool's result gets its user turn opened; the
  template leaves that one out.
