# Nemotron goldens

What each release's own `chat_template` writes, at a pinned commit.

| release | repo | `driver_args` |
|---|---|---|
| `nemotron3_super` | `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16` | `{"format": "super"}` |
| `nemotron3_super_nvfp4` | `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4` | `{"format": "super"}` |
| `nemotron3_ultra` | `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16` | `{"format": "ultra"}` |
| `nemotron3_nano` | `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` | `{"format": "nano"}` |
| `nemotron3_nano_nvfp4` | `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4` | `{"format": "nano"}` |
| `nemotron3_nano_4b` | `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` | `{"format": "nano"}` |

- `releases.json`: repos, commits, `driver_args`, and each release's effort switch (`efforts`).
- `render.scenario.json`: OpenAI chat requests.
- `render.expected.json`: the rendered text and its tokens.

`src/golden.rs` checks them, and that a forced call fits the release's tokens:

```sh
RELEASE_DIR=DIR cargo test -p nemotron --target x86_64-unknown-linux-gnu -- --include-ignored
RELEASE_DIR=DIR uv run --with jinja2 --with tokenizers tests/drivers/release_goldens.py drivers/nemotron   # record
```

## Driver behaviour

- Effort: on Super, `low` sets `low_effort`; on Ultra, `medium` and `low` set `medium_effort`; the Nanos ignore effort.
- Call values are read by the tool's schema (`True`, `False`, `None` included); otherwise JSON where it parses, else a string.
- A conversation that opens on a tool result gets a user turn opened (the template omits it).
