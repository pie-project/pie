# Gemma goldens

What each release's own `chat_template` writes, at a pinned commit, so the
driver is held to the release and not to what pie served before it.

| release | repo | `driver_args` |
|---|---|---|
| `gemma2_2b`, `gemma2_9b`, `gemma2_27b` | `unsloth/gemma-2-{2b,9b,27b}-it` | `{ format = "gemma2" }` |
| `gemma3_1b`, `gemma3_4b`, `gemma3_12b`, `gemma3_27b` | `unsloth/gemma-3-{1b,4b,12b,27b}-it` | `{ format = "gemma3" }` |
| `gemma4_e2b`, `gemma4_e4b` | `google/gemma-4-{E2B,E4B}-it` | `{ format = "gemma4" }` |
| `gemma4_12b`, `gemma4_26b_a4b`, `gemma4_31b` | `google/gemma-4-{12B,26B-A4B,31B}-it` | `{ format = "gemma4", thought_cue = true }` |

Google's Gemma 2 and 3 repos are gated, so those are mirrors.

- `releases.json`: the repos, their commits and the `driver_args` of each.
- `render.scenario.json`: OpenAI chat requests; tools, calls and thinking are
  Gemma 4's alone, and Gemma 2 and Gemma 3 1B take no pictures.
- `render.expected.json`: for each, the text the release's template renders
  and the tokens its tokenizer encodes that to, or the words the template
  refuses the conversation in.
- `marked.json`: the rows whose messages spell a marker. The release makes
  that marker of them and the driver does not: each row names the markers
  and holds the driver's tokens, the release's staying beside them in
  `render.expected.json`. `GOLDEN_WRITE=1` writes it anew.

`src/golden.rs` checks both. The text needs nothing on hand; the tokens, and
a forced call spelled in them, need the releases' tokenizers:

    RELEASE_DIR=DIR cargo test -p gemma --target x86_64-unknown-linux-gnu -- --include-ignored

To record, from the repo's root:

    RELEASE_DIR=DIR uv run --with jinja2 --with tokenizers tests/drivers/release_goldens.py drivers/gemma

A picture is one mark in the text. The releases' processors write its tokens
there, Gemma 3's between blank lines, and so does the driver.

No golden covers what a model answers: how calls and thoughts are read is
held by unit tests alone.

## What changes from the templates pie served

Intended: the host's templates were not the releases'.

- Gemma 2 and 3 were `User: …` and `Assistant:` lines. They are now turns
  between `<start_of_turn>` and `<end_of_turn>`.
- Gemma 4's tools, calls and results were dropped, and its thoughts and calls
  streamed out as content. Each is now written and read.
- Gemma 4 also stops on `<|tool_response>`, as its `generation_config.json`
  has it.

Gemma 4 without tools or thinking is otherwise unchanged.

## Where the releases leave a choice

- Gemma 2's template refuses a system message, and Gemma 2's and 3's refuse
  roles that do not alternate: a 400, in the template's words.
- Gemma 2's and 3's templates say nothing of tools, and would drop them and
  past calls in silence. The driver refuses both, unless `tool_choice` is
  `none`.
- Gemma 4 thinks only when asked. A request that gives a `reasoning_effort`
  asks; which effort makes no difference, as the template has no words for it.
- Gemma 4 with thinking on opens its own thought, so a forced call or a JSON
  `response_format` is held from the first token and no thought comes first.
  Only after a tool's result does the cue open the thought; the grammar then
  waits for it to close.
- A result that follows no call is dropped, as Gemma 4's template drops it.
- Gemma 3's template takes the first part alone of a system message of several.
  The driver writes them all.
- Past thoughts are written only after the last user message; with
  `chat_template_kwargs.preserve_thinking`, a turn that made calls keeps its
  own too, as Gemma 4's template does.

DiffusionGemma is not this driver's: it draws a block at a time.
