# Kimi goldens

What the releases' own encoder writes, at a pinned commit, so the driver is
held to the release and not to what pie served before it.

| release | repo |
|---|---|
| `kimi_k3` | `moonshotai/Kimi-K3` |
| `kimi_k31_pro` | `moonshotai/Kimi-K3.1-Pro` |

The two write the same, so `driver_args` states nothing. Neither has a Jinja
template: `encoding_k3.py` writes a conversation as segments, and
`tokenization_kimi.py` encodes each by itself.

- `releases.json`: the repos, their commits, and the split and size of their
  tokenizers, which a rank file does not state.
- `render.scenario.json`: OpenAI chat requests.
- `render.expected.json`: for each, the text the release's encoder writes and
  the tokens it is encoded to, or the words the encoder refuses it in.

`src/golden.rs` checks both. The text needs nothing on hand; the tokens, and
a forced call spelled in them, need the releases' `tiktoken.model`
and `tokenizer_config.json`:

    RELEASE_DIR=DIR cargo test -p kimi --target x86_64-unknown-linux-gnu -- --include-ignored

To record, from the repo's root:

    RELEASE_DIR=DIR uv run --with tiktoken --with jinja2 --with tokenizers tests/drivers/kimi_goldens.py drivers/kimi

No golden covers what a model answers: how its tags are read is held by unit
tests alone.

## What changes from the template pie served

Intended: the host's template was not the releases'.

- The model thinks first unless asked not to. The host's cue always opened
  `response`.
- The thinking-effort message, the tools, past calls, their results and the
  `tool_choice` and `response_format` messages are written. The host dropped
  them.
- A past answer carries its `think` element, empty where it had no reasoning.
- The tags the model closes its answer with are no longer content.

## Where the releases leave a choice

- The encoder takes the efforts `low`, `high` and `max`, and refuses `medium`,
  though its message to the model names it: a 400, in the encoder's words. A
  request that gives none has `max`, the release's default.
- A tool named in `tool_choice` has no message of its own. The grammar alone
  holds the model to it.
- A forced call follows the reasoning and an empty `response`, at once.
- Results are written in the order of their calls. Where one answers no call,
  the encoder keeps the order they came in and names one without a `name` by
  its place. The driver names it by the call its id gives.
- A user's `name` is not written: the wire does not carry it.
- Pictures are refused: pie serves these models without a vision tower.
- Text that spells a control token stays text, as the release encodes it. The
  host's encoder has no such mode, so the driver cuts the spelling in two
  where the release's split does.
