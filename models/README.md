# Models

Each `.poem` file here is a model family, written in Starlark against
[`crates/poem`](../crates/poem). Shared helpers live in [`lib/`](lib); they load
each other as `//lib/…`, and a family loads them by a path relative to itself
(`./lib/nn.poem`). How a release's checkpoint is read onto a family's program
is [`importers/<family>.poem`](../importers)'s: its `checkpoints(b, s, m)`
reads the family's dimensions as the family states them, loading
`../models/<family>.poem` for its `config` (`config(**m.args)`, `m.args` the
arguments the program was built with). Each format it lists states how a
release's quantized leg is told (`checkpoint(..., told = told)`, the codec's
`told` reading the scales a release keeps beside its codes): codes no stored
type names a dtype of are held at what it tells, and refused in a format
that states none. An importer loads its family's file; no model's file
loads an importer.

| Name | Purpose |
|---|---|
| `def model(size = ..., ...)` | The program its arguments name (`ztensor import --arch qwen3.poem -a size=8b`, `[model] arch` and `args`): its weights, state and traced forward pass, as `program(...)` returns them |
| `def config(size = ..., ...)` | The dimensions `model` is built of, of the same arguments, through `sized(...)`: what the family's importer reads a release by. An argument named for a field of the size states it over the size's (`-a hidden=256`), refused where the size has no such field |
| `SIZES` | Each size's dimensions, by the name `-a size=` gives it: a size key names the release within its family, without the family's name (`base`, `0p6b`, `t12_35m`), a version or fraction with `p` for its point (`v4p1_flash`, `d0p8b`); a miniature is a size amended (`amended(SIZES["27b"], layers = 8)`), and `model` reads its size through `sized(...)` (both `lib/sizes.poem`) |
| `TOKENIZER` | The tokenizer, with the special tokens it pins |
| `media.image(...)` | How the host resizes and cuts pictures into patch rows, for a vision model |
| `precisions(target)` | How an import to `target` lays the weights' dtypes out, by group |

No Rust code names a model family, and a model states no chat format: the
driver serving it writes its turns (see [`drivers/README.md`](../drivers/README.md)).

- `tokenizer.byte_bpe(...)`, `tokenizer.char_bpe(...)`, `tokenizer.unigram(...)`,
  `tokenizer.wordpiece(...)` and `tokenizer.sentencepiece_bpe(...)` build a
  tokenizer a field of the model's state holds (its vocabulary size, special
  tokens and roles), and the family's importer states where its vocabulary is read from
  (`b.read_tokenizer(s.tok, [paths])`).
- `media.image(...)` declares how the host resizes and cuts images into RGB
  patch rows before the forward pass normalizes and positions them.

## Runtime catalog

Pie reads this directory at run time, as `share/pie/models` beside its
executable or in the package that ships it, and in a checkout from here
(`crates/daemon/src/paths.rs`). When `[runtime] models_dir` is configured (or
`--models-dir` is passed to offline tools), `.poem` packages in that overlay
directory override or extend the shipped catalog without rebuilding Pie.

`PIE_MODELS_DIR` names a models directory to read in place of the shipped
one, by the server and the tools alike. The tests and the tuners read this
directory of the checkout they are built in unless `PIE_MODELS_DIR` names
another.

## Package naming

1. **Flat namespace**: Do not group packages into modality/task subdirectories
   (`llm/`, `vlm/`, `audio/`); express multimodality through package
   declarations (`parts`, `generative`, etc.). Only `lib/` is a subdirectory
   under `models/`.
2. **Topology over marketing**: A package name identifies a shared
   architecture lineage (`model` and its importer), not a model size or
   release edition (which live in `SIZES`, named by `-a size=`). Treat package names as stable keys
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
     on first-generation packages and start numbering at `2` (`flux` →
     `flux2`, `inkling` → `inkling2`, `llama` → `llama3`; `falcon`, `infix`,
     `whisper`).
   - **Disambiguate, don't tag**: Never add `_vl`, `_asr`, `_tts`, `_embed`,
     `_image` as category tags on standalone models (`bert`, `xlm_roberta`,
     `whisper`, `sdxl`, `gemma4`). Use them only when part of the proper name
     (`f5_tts`, `nomic_embed`, `z_image`, `paddleocr_vl`) or to separate
     distinct graphs within the same family/generation (`qwen3` vs `qwen3_vl`
     vs `qwen3_asr` vs `qwen3_embed`).
