# DeepSeek goldens

What compat did for the DeepSeek template, recorded so the driver can be
held to it with no DeepSeek model on hand:

- `parse.*.json`: model outputs (plain, thinking, one or two calls, text
  then a call, a call cut short, calls with no tools, nested JSON, unicode),
  each tokenized, and the events compat's demux answered for each token,
  with each token's bytes.

- `cue.expected.json`: not compat's but the releases' own. Conversations with
  thinking asked for, refused and unsaid, as the chat templates of V3, R1, an
  R1 distill, R1-0528, V3.1 and V3.2-Exp and the encoders of V3.2 and V4
  write them, beside the `driver_args` each is served with. `harness/cue.py` renders them, at pinned revisions. A
  test spells the driver's tokens back, so it needs no tokenizer.

`src/golden.rs` checks the driver against them; the parse test runs on the
recorded bytes alone.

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

The parse set was recorded by building compat natively, its
host boundary served by the host's own DeepSeek template, over the requests
`harness/scenarios.py` writes. Both are gone from pie, so the set is a
frozen record: a new case is written from a reviewed run of the driver.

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
