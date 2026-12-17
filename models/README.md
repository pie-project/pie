# Models

Each `.poem` file (or directory of `.poem` files) here is a model package,
written in Starlark against [`crates/poem`](../crates/poem). Shared helpers
live in [`lib/`](lib) and load each other as `//lib/…`; a program's own files
load by a path relative to themselves (`./lib/nn.poem`).

| Entry | Purpose |
|---|---|
| `MODELS`, `PUBLISHED` | Model metadata (`template`, `tokenizer`, parts, drafters, declarative `schema(...)` serving recipes), and published draft heads |
| `declare(id, deploy)` | Weights (`linear`, `embed`, `expert_bank`, `weight`), composable `module(s, forward)` blocks, and `state(shape, dtype)` declarations; each field's path (`layers.3.attn.q`, `layers.3.attn.kv`) names its parameter/state in the trace |
| `media(id, deploy)` | Image framing (`patch`, `block`, `mrope`, delimiters, `frame(h, w, budget)`) for vision models |
| `forward(m, inputs)` | The traced forward pass; calls declared `module`s and hands each `state(...)` handle to the ops that read and write it |

Deployments follow the naming convention
`{id}[-{part}…][-{drafter}]-{weights…}-kv-{kv}[-yarn{f}][-tap.{key}][-tp{n}]`.
How a release's checkpoint is read onto a model is no model's concern: each
family's importer, `importers/<family>.star`, maps it, and the quantized
formats (block FP8, per-channel FP8, MXFP8, NVFP4) are decoded by
`importers/lib/codec.star`.

## Tokenizers and media

No Rust code names a model family, and a model states no chat format: the
driver serving it assembles its turns.

- `tokenizer.byte_bpe(...)`, `tokenizer.char_bpe(...)`, `tokenizer.unigram(...)`,
  `tokenizer.wordpiece(...)` and `tokenizer.sentencepiece_bpe(...)` build a
  tokenizer a field of the model's state holds (its vocabulary size, special
  tokens and roles), and `b.read_tokenizer(s.tok, [paths])` in
  `checkpoints(b, s)` states where its vocabulary is read from.
- `media(id, deploy)` declares how the host resizes and cuts images into RGB
  patch rows before the forward pass normalizes and positions them.

## Runtime catalog

Pie reads this directory at run time, as `share/pie/models` beside its
executable or in the package that ships it, and in a checkout from here
(`crates/daemon/src/paths.rs`). When `[runtime] models_dir` is configured (or
`--models-dir` is passed to offline tools), `.poem` packages in that overlay
directory override or extend the shipped catalog without rebuilding Pie.

## Package naming

1. **Flat namespace**: Do not group packages into modality/task subdirectories
   (`llm/`, `vlm/`, `audio/`); express multimodality through package
   declarations (`parts`, `generative`, etc.). Only `lib/` is a subdirectory
   under `models/`.
2. **Topology over marketing**: A package name identifies a shared
   architecture lineage (`model`/`checkpoints`), not a model size or release
   edition (which live in `SPECS` `id`s). Treat package names as stable keys
   used by `.zt` artifact stamps and `[runtime] models_dir` overlays.
3. **Grammar — `{family}{gen}[_{qualifier}].poem`** (lowercase `a-z`, `0-9`,
   `_` only):
   - **Tight binding (family + generation)**: Attach generation digits directly
     with no `_`, `.`, or `v` (`llama4`, `gemma4`, `deepseek4`, `qwen25`,
     `qwen35`, `flux2`, `glm5`, `mimo2`).
   - **Loose binding (`_`)**: Reserve `_` for compound proper nouns
     (`gpt_oss`, `fish_drama3`, `cohere_transcribe`), letter+digit sub-series
     (`kimi_k3`, `minimax_m3`, `f5_tts`), and trailing variant/role qualifiers
     (`_moe`, `_vl`, `_next`).
   - **Consistent lineage stem**: Siblings in one family share the same stem
     (`hunyuan4` + `hunyuan3_image`, never `hy4` + `hunyuan_image3`).
4. **Word order & minimal disambiguation**:
   - **Family+generation before qualifier**: Always lead with lineage so `ls`
     groups siblings together (`gemma4_diffusion`, `hunyuan3_image`,
     `qwen25_vl`, `glm5_next`).
   - **Zero-suffix default**: Omit `_dense`, `_base`, `_llm` on the default
     architecture of a generation (`qwen3`, not `qwen3_dense`). Always omit `1`
     on first-generation packages and start numbering at `2` (`llama` →
     `llama2`, `flux` → `flux2`, `mistral` → `mistral3`, `inkling` →
     `inkling2`, `falcon`, `infix`, `whisper`).
   - **Disambiguate, don't tag**: Never add `_vl`, `_asr`, `_tts`, `_embed`,
     `_image` as category tags on standalone models (`bert`, `xlm_roberta`,
     `whisper`, `sdxl`, `gemma4`). Use them only when part of the proper name
     (`f5_tts`, `nomic_embed`, `z_image`, `paddleocr_vl`) or to separate
     distinct graphs within the same family/generation (`qwen3` vs `qwen3_vl`
     vs `qwen3_asr` vs `qwen3_embed`).
