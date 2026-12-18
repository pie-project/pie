# turns goldens

What each release's own `chat_template` writes, at a pinned commit, so the
driver is held to the release.

| release | repo | `driver_args` |
|---|---|---|
| `phi4` | `microsoft/phi-4` | `{ format = "phi4" }` |
| `phi4_mini` | `microsoft/Phi-4-mini-instruct` | `{ format = "phi4_mini" }` |
| `falcon_7b_instruct` | `tiiuae/falcon-7b-instruct` | `{ format = "falcon" }` |

- `releases.json`: the repos, their commits and the `driver_args` of each.
- `render.scenario.json`: OpenAI chat requests (no, empty and padded system
  messages, history, blank lines, unicode, code, a message that spells a
  turn marker, empty turns).
- `render.expected.json`: for each, the text the release's template renders
  and the tokens its tokenizer encodes that to.

`src/golden.rs` holds the driver to the text each release's template writes;
it needs nothing on hand.

## Recording

From the repo's root; it downloads the releases into `DIR`:

    RELEASE_DIR=DIR uv run --with jinja2 --with tokenizers tests/drivers/release_goldens.py drivers/turns

Record only from the release's own repo, or from a mirror whose template is
known to be the release's: mirrors edit templates.

## What the driver writes

- A base model's chat is refused: such a model has no chat template.
- A base model's completion opens on its tokenizer's `bos`, where the model
  states that role, as the release's tokenizer opens it.
- `tools` and past calls are refused by name; `tools` under
  `tool_choice: none` are not.

## Where the driver is looser than a template

Falcon-Instruct's refuses two turns of one role in a row and a system message
past the first. The driver writes them, each by its pattern.
