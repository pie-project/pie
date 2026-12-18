# Kimi goldens

What the releases' own encoder (`encoding_k3.py`, `tokenization_kimi.py`)
writes, at a pinned commit. Both releases write the same, so `driver_args` is empty.

| release | repo |
|---|---|
| `kimi_k3` | `moonshotai/Kimi-K3` |
| `kimi_k31_pro` | `moonshotai/Kimi-K3.1-Pro` |

- `releases.json`: repos, commits, and tokenizer split and size.
- `render.scenario.json`: OpenAI chat requests.
- `render.expected.json`: the encoded text and its tokens, or the encoder's refusal.

`src/golden.rs` checks them; the tokens need the releases' `tiktoken.model`
and `tokenizer_config.json`:

```sh
RELEASE_DIR=DIR cargo test -p kimi --target x86_64-unknown-linux-gnu -- --include-ignored
RELEASE_DIR=DIR uv run --with tiktoken --with jinja2 --with tokenizers tests/drivers/kimi_goldens.py drivers/kimi   # record
```

## Driver behaviour

- Thinks first unless asked not to. Efforts: `low`, `high`, `max` (default); `medium` is a 400.
- Past answers carry their `think` element, empty when there was none; closing tags are not content.
- A tool named in `tool_choice` is enforced by grammar only; a forced call follows the reasoning and an empty `response`.
- Results are written in call order; one without a `name` is named by the call its id gives.
- A user's `name` is not written. Pictures are refused.
- Text that spells a control token stays text.
