# Llama goldens

What each release's own `chat_template` writes, at a pinned commit, so the
driver is held to the release and not to what pie served before it.

| release | repo | `driver_args` |
|---|---|---|
| `llama31_8b` | `RedHatAI/Meta-Llama-3.1-8B-Instruct-FP8` | `{ format = "llama31" }` |
| `llama32_1b` | `RedHatAI/Llama-3.2-1B-Instruct-FP8` | `{ format = "llama32" }` |
| `llama33_70b` | `RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic` | `{ format = "llama31" }` |
| `llama4_scout` | `RedHatAI/Llama-4-Scout-17B-16E-Instruct-FP8-dynamic` | `{ format = "llama4" }` |
| `llama4_maverick` | `RedHatAI/Llama-4-Maverick-17B-128E-Instruct-FP8` | as Scout |

Meta's repos are gated, so these are mirrors. The last four say their
tokenizer files were synced from Meta's on 2026-12-02. Not every mirror
keeps the release's template: `unsloth/Llama-4-Maverick-17B-128E-Instruct`
and `NousResearch/Meta-Llama-3.1-8B-Instruct` do not, and are not recorded
from.

- `releases.json`: the repos, their commits and the `driver_args` of each.
- `render.scenario.json`: OpenAI chat requests (system messages, history,
  padding, unicode, a message that spells a turn marker, tools, rounds of
  calls and results), at a fixed time; some are Llama 4's alone.
- `render.expected.json`: for each, the text the release's template renders
  and the tokens its tokenizer encodes that to.
- `marked.json`: the rows whose messages spell a marker. The release makes
  that marker of them and the driver does not: each row names the markers
  and holds the driver's tokens, the release's staying beside them in
  `render.expected.json`. `GOLDEN_WRITE=1` writes it anew.

`src/golden.rs` checks both. The text needs nothing on hand; the tokens need
the releases' tokenizers:

    RELEASE_DIR=DIR cargo test -p llama --target x86_64-unknown-linux-gnu -- --include-ignored

To record, from the repo's root:

    RELEASE_DIR=DIR uv run --with jinja2 --with tokenizers tests/drivers/release_goldens.py drivers/llama

No golden covers what a model answers: how calls are read is held by unit
tests alone.

## What changes from the templates pie served

Intended: the host's templates were not the releases'.

- Llama 3 describes tools in the first user turn, the template's default. The
  host described them in the system turn.
- Llama 3.1, 3.2 and 3.3 write the request's own date. The host wrote 26 Jul
  2024, as 3.1's and 3.3's templates do given no date; their goldens hand the
  templates the scenario's (`dated` in releases.json).
- Llama 4 was `User: …` and `Assistant:` lines. Its tools and their results
  were dropped.

Llama 3.1 and 3.3 without tools are unchanged but for the date.

## Where the driver goes past a template

- Llama 3's refuses a past turn of several calls. The driver writes them
  after one another, `; ` between, which is also how it reads an answer's.
- Llama 4's writes no system turn, and so no tools, for an empty system
  message beside tools. The driver takes it as no message.
- Calls in an answer go out when the turn ends. Until then, an answer that
  opens as a call would is held whole where tools can be called.
