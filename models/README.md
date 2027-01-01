# Models

Each `.poem` file defines a model family in Starlark against
[`crates/poem`](../crates/poem). Shared helpers live in [`lib/`](lib), and
checkpoint importers live in [`importers/<family>.poem`](../importers). Models
do not define chat templates; [drivers](../drivers/README.md) do.

## Exports

| Name | Purpose |
|---|---|
| `def model(size = ..., ...)` | Program definition (`--arch qwen3.poem -a size=8b`; `[model] arch` and `args`) |
| `def config(size = ..., ...)` | Dimensions used by `model`; `-a hidden=256` overrides individual fields |
| `CONTEXT` | Max context length per size |
| `SIZES` | Dimension presets keyed by `-a size=` (`0p6b`, `v4p1_flash`, `p` = decimal point) |
| `TOKENIZER` | Tokenizer spec and special tokens |
| `media.image(...)` | Image resize and patching rules (vision models) |

## Precision & defaults

- **Compute dtype (`dtype`)**: Precision ops compute in (`bf16` default, `f32`
  via `-a dtype=f32`, or quantized activations like `e4m3tile128a8`). `f16` is
  supported only on models without KV cache that accept `f16` end-to-end
  (e.g., F5-TTS, DINOv3). Weight storage precision is determined by the `.zt`
  artifact.
- **KV cache dtype (`kv_dtype`)**: Set via `-a kv_dtype=e4m3` (applies to any
  untyped KV `state`, even if `model(...)` does not take the argument).
- **Import precision (`precisions(target, c)`)**: Defined in the importer to
  override `ztensor import --precision` per weight path (default: layer
  projections and routed experts use `target`; embeddings, heads, routers, and
  optional parts stay at compute dtype):
  ```python
  def precisions(target, _c):
      return {"embed": target, "tower.**": compute(target)}
  ```
- **Default driver (`serves`)**: Importers set `serves = "chatml.wasm"` (or
  `def serves(c)`), embedded into the `.zt` so `pie-server --weights` works
  without `--driver`.

## Write a model

Two files, no build step. Minimal Qwen 3 0.6B (`models/tiny.poem`):

```python
load("./lib/elemwise.poem", "residual_add")
load("./lib/nn.poem", "attention", "rmsnorm", "swiglu")
load("./lib/text_tokenizers.poem", "QWEN3_TOKENIZER")

def layer(hidden, heads, kv_heads, head_dim, inter):
    s = struct(
        attn_norm = rmsnorm(hidden),
        attn = attention(hidden, heads, kv_heads, head_dim, state([tokens, 2, kv_heads, head_dim]), 1000000.0, eps = 1e-6, qk_norm = "head"),
        mlp_norm = rmsnorm(hidden),
        mlp = swiglu(hidden, inter),
    )

    def forward(s, y, inputs, positions):
        y = residual_add(s.attn(s.attn_norm(y), inputs, positions), y)
        return residual_add(s.mlp(s.mlp_norm(y)), y)

    return module(s, forward)

def model(layers = 28):
    s = struct(
        embed = embed(151936, 1024),
        layers = [layer(1024, 16, 8, 128, 3072) for _ in range(layers)],
        norm = rmsnorm(1024),
        tokenizer = QWEN3_TOKENIZER,
    )

    def forward(s, inputs):
        y = s.embed(inputs.tokens())
        for layer in s.layers:
            y = layer(y, inputs, inputs.positions())
        output("logits", ops.linear.lm_head(s.norm(y.read()), s.embed))

    return program(s, forward, meta = {"format": "qwen3"})
```

Matching importer (`importers/tiny.poem`):

```python
load("./lib/codec.poem", "read_weight")

LAYER = {
    "attn_norm.w": "input_layernorm",
    "attn.q": "self_attn.q_proj",
    "attn.k": "self_attn.k_proj",
    "attn.v": "self_attn.v_proj",
    "attn.o": "self_attn.o_proj",
    "attn.q_norm.w": "self_attn.q_norm",
    "attn.k_norm.w": "self_attn.k_norm",
    "mlp_norm.w": "post_attention_layernorm",
    "mlp.gate": "mlp.gate_proj",
    "mlp.up": "mlp.up_proj",
    "mlp.down": "mlp.down_proj",
}

def read(b, s):
    read_weight(b, s.embed, "model.embed_tokens.weight")
    read_weight(b, s.norm.w, "model.norm.weight")
    for l, layer in enumerate(s.layers):
        for path, name in LAYER.items():
            w = layer
            for field in path.split("."):
                w = getattr(w, field)
            read_weight(b, w, "model.layers.{}.{}.weight".format(l, name))

def checkpoints(b, s, c):
    b.read_tokenizer(s.tokenizer, ["tokenizer.json"])
    return [checkpoint(
        "hf",
        recognizes = lambda ckpt: has("model.layers.0.self_attn.q_norm.weight"),
        states = {"rope_theta": 1000000.0, "rms_norm_eps": 1e-6},
        extra = read,
    )]
```

Check, import, and verify against the CPU reference (with `PIE_MODELS_DIR` set):

```bash
ztensor check qwen3-0.6b --arch tiny.poem
ztensor import qwen3-0.6b --arch tiny.poem -o tiny.zt
pie-server --engine cpu --arch tiny.poem -a dtype=f32 --weights tiny.zt --driver chatml.wasm
```

- Run `ztensor words` (`x.`, `inputs.`, `ops.attn.`, `b.`) to inspect available
  built-ins; see [`lib/nn.poem`](lib/nn.poem) and [`apertus.poem`](apertus.poem)
  for reference.
- Verify numerical parity on `cpu` with `-a dtype=f32` via `/v1/completions`
  (`"prompt": [token_ids]`, `"prompt_logprobs": 5`).

## Lookup order

1. `share/pie/models` next to the binary (or `models/` in a source checkout).
2. `PIE_MODELS_DIR` replaces the default directory.
3. `[runtime] models_dir` / `ztensor --models-dir` overlays additional or
   modified files on top.

## Naming

`{family}{gen}[_{qualifier}].poem`, lowercase `a-z0-9_`, flat (only `lib/` is a
subdirectory). File names are stable keys stored in `.zt` artifacts.

- Attach generation directly (`llama4`, `qwen25`, `flux2`); omit `1` on the
  first generation (`flux`, `inkling`).
- Use `_` only for compound names (`gpt_oss`), letter series (`kimi_k3`), and
  qualifiers (`_moe`, `_vl`, `_next`).
- Keep lineage first so siblings sort together (`qwen25_vl`, `glm5_next`).
- Omit default suffixes (`qwen3`, not `qwen3_dense`); keep sizes in `SIZES`.
