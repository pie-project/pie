# [INST] goldens

What each release's own `chat_template` writes, at a pinned commit, so the
driver is held to the release and not to what pie served before it.

| release | repo | `format` | besides |
|---|---|---|---|
| `llama2_7b_chat` | `RedHatAI/Llama-2-7b-chat-hf-FP8` | `sys` | |
| `mistral_7b_v0p1` | `mistralai/Mistral-7B-Instruct-v0.1` | `v1` | |
| `mixtral_8x7b` | `mistralai/Mixtral-8x7B-Instruct-v0.1` | `v1` | |
| `mistral_7b_v0p3` | `mistralai/Mistral-7B-Instruct-v0.3` | `v3` | |
| `mixtral_8x22b` | `mistralai/Mixtral-8x22B-Instruct-v0.1` | `v3` | |
| `ministral_8b` | `mistralai/Ministral-8B-Instruct-2410` | `v3_tight` | |
| `mistral_small_3p1_24b` | `mistralai/Mistral-Small-3.1-24B-Instruct-2503` | `v7` | `default_system` |
| `devstral_small_24b` | `unsloth/Devstral-Small-2505` | `v7` | `default_system`, `tools = false` |

Two are mirrors. Meta's Llama 2 is gated; this mirror says it was synced
from it on 2026-12-02. Mistral's own Devstral repo has no template, so the
mirror's is the only one to hold to; it writes no tools, and neither does the
driver until Mistral states how.

- `releases.json`: the repos, their commits and the `driver_args` of each,
  the default system messages in full.
- `render.scenario.json`: OpenAI chat requests at a fixed time (one of them
  the day after a leap day), some for the formats that take them alone.
- `render.expected.json`: for each, the text the release's template renders
  and the tokens its tokenizer encodes that to.
- `marked.json`: the rows whose messages spell a marker. The release makes
  that marker of them and the driver does not: each row names the markers
  and holds the driver's tokens, the release's staying beside them in
  `render.expected.json`. `GOLDEN_WRITE=1` writes it anew.

`src/golden.rs` checks both. The text needs nothing on hand; the tokens need
the releases' tokenizers:

    RELEASE_DIR=DIR cargo test -p inst --target x86_64-unknown-linux-gnu -- --include-ignored

To record, from the repo's root:

    RELEASE_DIR=DIR uv run --with jinja2 --with tokenizers tests/drivers/release_goldens.py drivers/inst

No golden covers what a model answers: how calls are read is held by unit
tests alone.

## The default system message

`default_system` is what a conversation with no system message is given. Its
`{today}` and `{yesterday}` are the request's dates, in UTC. `""`, or leaving
it out, gives none. A request's own system message, an empty one too, takes
its place.

## What changes from the templates pie served

Intended: the host's templates were not the releases'.

- Llama 2, Mistral 7B and Mixtral were the messages' bare text, with no bos
  and no markers.
- Ministral, Mistral Small and Devstral were `User: …` and `Assistant:` lines.
- Tools and their results were dropped, and past calls written in ChatML's
  form. They are written as the release writes them, or refused by name.
- Mistral Small and Devstral get their release's default system message.

## What the templates do that may surprise

Kept, because the releases do it:

- v3 writes the system message in the last user turn, and only where that
  turn ends the conversation: while the model answers a tool's result, it
  sees no system message.
- v3 writes a tool's description, and a result, unescaped: a quote inside
  breaks the JSON around it.
- v3 writes no text of a past turn that made calls.

## Where the driver goes past a template

- Messages of one role in a row are joined, a blank line between, in every
  format. v1's and v7's templates do so; the others refuse them.
- System messages ahead of the conversation are joined in every format but
  v7, which writes each. `sys` and v3 refuse one later on.
- A call's id is written as nine letters or digits, the only kind the
  templates take: an API's id is given one, the same one each time, in the
  prompt alone.
