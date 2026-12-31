# Models

Each `.poem` file here is a model family, written in Starlark against
[`crates/poem`](../crates/poem). Shared helpers are in [`lib/`](lib). How a
release's checkpoint maps onto a family is in
[`importers/<family>.poem`](../importers). A model states no chat format; its
[driver](../drivers/README.md) does.

A family defines:

| Name | Purpose |
|---|---|
| `def model(size = ..., ...)` | The program its arguments name (`--arch qwen3.poem -a size=8b`; `[model] arch` and `args`) |
| `def config(size = ..., ...)` | The dimensions `model` is built from; `-a hidden=256` overrides one field of the size |
| `CONTEXT` | The longest context each size's release serves |
| `SIZES` | Each size's dimensions, by the name `-a size=` gives it (`0p6b`, `v4p1_flash`: `p` for a point) |
| `TOKENIZER` | The tokenizer and its special tokens |
| `media.image(...)` | How the host resizes and patches pictures (vision models) |

`dtype`, on an op or a layer, is the precision it **computes** in: `bf16`,
`f32`, or one that quantizes its activations (`e4m3tile128a8`). Unstated, it
is the deployment's: bf16, or the float the model is asked for, as it is
imported and as it is served (`-a dtype=f32`), which an engine lacking kernels
for it refuses. In f16 a model computes only where its program takes f16
throughout and keeps no kv (F5-TTS, DINOv3): another is refused, as it is read,
by the line of the program that does not take it (``input `mel` is f32, bf16 or
i32, not F16``), or as it is loaded, by the op with no f16 kernel. What a
weight is stored at is the `.zt`'s to say. A family whose releases quantize
activations takes `dtype` (and `experts_dtype`) as arguments; an import fills
them in from the release.

`kv_dtype` (`-a kv_dtype=e4m3`) is the dtype the kv is kept at: a `state` stating
none is kept at it, so a model with a kv is asked it whether its `model(...)`
takes the argument or not. How the rows are packed is the host's to pick.

How an import to a target (`ztensor import --precision`) stores a family's
weights is in its importer, as `precisions(target, c)`: only what departs from
the default, by path.

```python
def precisions(target, _c):
    return {"embed": target, "tower.**": compute(target)}
```

An importer also names the driver that answers for the family, as `serves =
"chatml.wasm"` (or `def serves(c)` where sizes differ): a `.zt` carries it
beside its `.poem`, so `--weights` alone serves it.

By default a layer's products and the routed experts take the target; tables,
heads, routers, what stands once and an optional part stay at the compute
dtype. `text_encoder(target)` (`importers/lib/stored.poem`), said of a text
encoder's weights, holds its layers at 8 bits where they weigh over 2 GiB in
bf16.

## Write a model

Two files, no build. This is Qwen 3 0.6B whole, `models/tiny.poem`:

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
        # `.read()`: only the rows a request reads out.
        output("logits", ops.linear.lm_head(s.norm(y.read()), s.embed))

    return program(s, forward, meta = {"format": "qwen3"})
```

`s` holds what the model keeps: its weights, named by their place in it
(`layers.3.attn.q`), and its `state`, a sequence's rows. `forward` computes
over the rows of every request at once; a weight takes part once it is cast
(`w.cast(dtype.f32)`). What states no dtype, a weight, an input, a state or a
cast (`x.cast()`), is of the one the program computes in; a kv, of the
deployment's: bf16, or f32 where the program is asked for f32.

And how a release's tensors land in it, `importers/tiny.poem`:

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

`c` is what the model file's `config(...)` returns, where it has one, and in
`c.args` the arguments the model was opened with.
`recognizes` tells the checkpoint from others by the tensors it holds;
`states` is what its `config.json` has to say, for what no shape shows.

What may be called is listed by `ztensor words` (`ztensor words x.` for a
value's methods, `inputs.`, `ops.attn.`, `b.` for an importer's reads);
[`lib/nn.poem`](lib/nn.poem) has the layers. [`apertus.poem`](apertus.poem)
is a small model with something of its own, and sizes.

Then, with `PIE_MODELS_DIR` naming this directory:

```bash
ztensor check qwen3-0.6b --arch tiny.poem      # says what does not fit
ztensor import qwen3-0.6b --arch tiny.poem -o tiny.zt
pie-server --engine cpu --arch tiny.poem -a dtype=f32 --weights tiny.zt --driver chatml.wasm
```

The `cpu` engine is the slow, plain reference: check the model there first.
`/v1/completions` with `"prompt": [token ids]` and `"prompt_logprobs": 5`
answers each prompt token's likeliest five, to hold against
`log_softmax(model(ids).logits)` in Transformers at f32: at `-a dtype=f32`
they agree to about a thousandth. Leave it out to
serve in bf16.

## Where Pie looks

- `share/pie/models` beside the executable, or this directory in a checkout.
- `PIE_MODELS_DIR` replaces it.
- `[runtime] models_dir` (or `ztensor --models-dir`) adds an overlay that
  overrides or extends it.

## Naming

`{family}{gen}[_{qualifier}].poem`, lowercase `a-z0-9_`, flat (only `lib/` is
a subdirectory). Names are stable keys: a `.zt` names its file and arguments, an overlay its file.

- Generation attaches directly: `llama4`, `qwen25`, `flux2`. No `1` on the
  first generation (`flux`, `inkling`).
- `_` only for compound names (`gpt_oss`), letter series (`kimi_k3`), and
  qualifiers (`_moe`, `_vl`, `_next`).
- Lineage first, so siblings sort together: `qwen25_vl`, `glm5_next`.
- No default suffixes (`qwen3`, not `qwen3_dense`), and no category tags
  unless they separate graphs in one generation (`qwen3` vs `qwen3_vl` vs
  `qwen3_embed`) or are part of the name (`z_image`).
- Sizes and editions are `SIZES` keys, not package names.
