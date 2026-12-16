# DeepSeek goldens

What compat did for the DeepSeek template, recorded so the driver can be
held to it with no DeepSeek model on hand:

- `render.*.json`: OpenAI chat requests (system prompts, history, thinking
  in history, tools, tool rounds, several calls and results, a forced call)
  and the prompt tokens compat built for each, with its stop tokens.
- `parse.*.json`: model outputs (plain, thinking, one or two calls, text
  then a call, a call cut short, calls with no tools, nested JSON, unicode),
  each tokenized, and the events compat's demux answered for each token,
  with each token's bytes.

- `cue.expected.json`: not compat's but the releases' own. Conversations with
  thinking asked for, refused and unsaid, as the chat templates of V3, R1, an
  R1 distill, R1-0528, V3.1 and V3.2-Exp and the encoders of V3.2 and V4
  write them, beside the `driver_args` each is served with. `harness/cue.py` renders them, at pinned revisions. One
  test spells the driver's tokens back, so it needs no tokenizer; another
  compares them over R1's tokenizer, not each release's own.

`src/golden.rs` checks the driver against them. A prompt is its text's tokens, the
text encoded whole as a release encodes it: the host encoded the system prompt
and the tools apart, and split a token where they meet in two recordings. The parse test runs on the
recorded bytes alone. The render test needs the tokenizer the goldens were
recorded with, so it is `#[ignore]`d:

    hf download deepseek-ai/DeepSeek-R1 tokenizer.json --revision 56d4cbbb4d29f4355bab4b9a39ccb717a14ad5ad --local-dir DIR
    DEEPSEEK_TOKENIZER=DIR/tokenizer.json cargo test -p deepseek --target x86_64-unknown-linux-gnu -- --include-ignored

(sha256 of that `tokenizer.json`: `ecb6f9fc369894346f0511f4074ca75cee5cd5f3b06d02f1ba35fcd39f8e121d`.)
DeepSeek-R1-Distill's tokenizers lack the tool-output tokens the template
marks results with, so the host refuses the template over them; R1's and
V3.1's have all of them.

What is not the release's, under "switch":

- V3.2 and V4 are checked on plain turns only. A past turn whose text still
  holds `<think>…</think>` is stripped of it as V3.1's template does; their
  encoders keep it. V4's reasoning-effort prefix is not written.
- V4.1 is not checked, and is known to differ: its template opens the system
  prompt on `<｜System｜>` and a thinking request's on a reasoning-effort line,
  and the driver writes neither.

## Recording

`harness/` builds compat natively in a work directory outside the repo
(the repo's compat crates are never touched), its host boundary served by
the host's own DeepSeek template (`dsh.rs`), and runs `golden.rs` in it:

    python3 harness/scenarios.py          # writes *.scenario.json
    python3 harness/setup.py WORK_DIR
    cd WORK_DIR/compat-openai
    DEEPSEEK_TOKENIZER=DIR/tokenizer.json GOLDEN_DIR=<this directory> \
        cargo test --target x86_64-unknown-linux-gnu golden

What compat did that the driver keeps:

- A past assistant turn's calls are written in the generic
  `<tool_call>{"name": …, "arguments": …}</tool_call>` form: the host's
  DeepSeek template wrote none of its own.
- The content held back where tools can be called is `<tool_call>`, so
  DeepSeek's own call markup streams out as content before the call is
  reported.
- Where a model states no `think_cue`, the cue is `<｜Assistant｜>` whether or
  not the request thinks, and the
  demux starts outside a thinking block: `<think>` streams out as content,
  and the block opens on the newline after it.
