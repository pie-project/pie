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
is the deployment's. What a weight is stored at is the `.zt`'s to say. A
family whose releases quantize activations takes `dtype` (and
`experts_dtype`) as arguments; an import fills them in from the release.

How an import to a target (`ztensor import --precision`) stores a family's
weights is in its importer, as `precisions(target, m)`: only what departs from
the default, by path.

```python
def precisions(target, _m):
    return {"embed": target, "tower.**": compute(target)}
```

An importer also names the driver that answers for the family, as `serves =
"chatml.wasm"` (or `def serves(m)` where sizes differ): a `.zt` carries it
beside its `.poem`, so `--weights` alone serves it.

By default a layer's products and the routed experts take the target; tables,
heads, routers, what stands once and an optional part stay at the compute
dtype.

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
