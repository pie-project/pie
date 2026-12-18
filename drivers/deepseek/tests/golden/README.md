# DeepSeek goldens

Recorded prompts and parse events, plus what the releases' own templates write
for thinking cues.

- `render.*.json`: OpenAI chat requests and the prompt tokens and stops built for each.
- `parse.*.json`: model outputs, tokenized, with the demux events per token.
- `cue.expected.json`: conversations with thinking on, off and unsaid, as each release renders them, with its `driver_args`.

Add render and parse cases from a reviewed driver run. `src/golden.rs` checks them. The render test needs R1's tokenizer:

```sh
hf download deepseek-ai/DeepSeek-R1 tokenizer.json --revision 56d4cbbb4d29f4355bab4b9a39ccb717a14ad5ad --local-dir DIR
DEEPSEEK_TOKENIZER=DIR/tokenizer.json cargo test -p deepseek --target x86_64-unknown-linux-gnu -- --include-ignored
```

(`tokenizer.json` sha256 `ecb6f9fc369894346f0511f4074ca75cee5cd5f3b06d02f1ba35fcd39f8e121d`.)

## Driver behaviour

- Past calls are written as `<tool_call>{"name": …, "arguments": …}</tool_call>`.
- Where tools can be called, `<tool_call>` is held back; DeepSeek's own call markup streams as content.
- With no `think_cue`, the cue is `<｜Assistant｜>`, and the block opens on the newline after `<think>`.
- V3.2 and V4 are checked on plain turns only; a past `<think>…</think>` is stripped, and V4's effort prefix is not written.
- V4.1 is not checked; the driver writes neither its `<｜System｜>` opener nor its effort line.
