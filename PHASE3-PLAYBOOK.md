# Phase 3 playbook: moving a model family to a program

This is the procedure for converting one old-style package (`models/<family>.poem`, binding
`SPECS` and `def model(c, deploy)`) into new-style programs (one family file plus one entry per
size, each binding `MODEL`). Each family is gated against its old deployments before the old
file is deleted. The pilot is qwen35 (W6, W8). Every rule below was learned there; the
**Pitfalls** section lists what actually went wrong.

This document is meant to be handed to one agent per family. The agent needs this file,
`REDESIGN-PLAN.md` (decision log), and the qwen35 sources as a worked example:

- family: `models/lib/qwen35.poem` (family code stays under `models/lib/`)
- entries: `models/qwen35_d0p8b.poem`, `models/qwen35_d9b.poem`, `models/qwen36_35b_a3b_mini.poem`
- gate harness: `crates/poem-compiler/tests/poem_compiler/equivalence/mod.rs`
- gate tests: `crates/poem-compiler/tests/poem_compiler/a_program_*.rs`,
  `a_routed_program_*.rs`

## 0. Rules (same as every workstream)

- Branch `redesign/w<N>-<family>` off `redesign/model-agnostic`; rebase, never merge main.
- No AI attribution in commits (no `Co-Authored-By: Claude…`, no `Claude-Session:`).
- Every commit builds: workspace build with the usual exclusions, clippy `-D warnings` on the
  crates touched, tests of `pie-poem` and `pie-poem-compiler`, `runtime --lib catalog`.
- Contract changes to `crates/poem` (new builtins, knobs, `model()` arguments) go to the leader
  **before** implementation. Changes confined to `.poem` files and the gate harness do not.
- Do not edit `models/lib/codec.poem` or other shared libs casually: it changes the digest of
  every old package that loads them (see Pitfalls). If a codec fix is needed, make it its own
  commit and report it.
- When the family is done, report its gate table to the leader: every old deployment × gate
  kind (`gate`, `gate_by_target`, `gate_as_stored`) × result (pass, fail with reason, or not
  applicable with reason).

## 1. Layout

| What | Where | Binds |
|---|---|---|
| Family (transition) | `models/lib/<family>.poem` | `def <family>(c, layers = None)` returning `model(...)`, plus readers |
| Entry, one per released size | `models/<family>_<size>.poem` | `SIZE = struct(...)`, `MODEL = <family>(SIZE)` |
| Miniature entry | `models/<family>_<size>_mini.poem` | `MODEL = <family>(SIZE, layers = n)` (experts likewise) |
| Old package (until deleted) | `models/<family>.poem` | `SPECS`, unchanged |

- The catalog only lists files binding `SPECS`. Entries are invisible to it until the serving
  switch (§9). The harness opens entries with `Source::dir(models())`.
- Entry files hold only numbers taken from the release's `config.json`. Every structural choice
  lives in the family, branching on the presence of `c` fields (`getattr(c, "vision", None)`).
- Loads inside new files are relative (`./`, `../`), never `//lib/`.
- When the last spec of the old file has moved, delete the old file, move the family to
  `models/<family>.poem` (fix its relative loads), and drop the "TRANSITION ONLY" header.

## 2. Translating a spec into an entry plus family

| Old | New |
|---|---|
| `spec("name", template=, tokenizer=, arch=, …dims)` | entry `SIZE = struct(…dims)`; tokenizer is a state field `s.tokenizer = tokenizer.byte_bpe(...)` read by `b.read_tokenizer`; template stays a driver concern |
| `schema(weights=, kv=)` lists | **gone**; weights come from the checkpoint as stored, or from the `weights` knob through `precisions(target)` (§5); kv from the knob, the default from `model(…, kv=)` |
| `def model(c, deploy)` branching on `deploy.drafter`, `deploy.parts` | one graph: every part declared; structure depending on a drafter branches on `s.<field> != None` |
| `roles(deploy, "proj").proj` to pick dtypes | leaves state no dtype; group labels (§5) |
| `deploy.layers`/`deploy.experts` (miniatures) | entry argument `layers=` / `experts=` |
| `checkpoints(m)` with `map=[(src, dst)]`, `states={…}` | `checkpoints(b, s)` returning `[checkpoint(name, recognizes=, extra=)]`; readers call `read_weight`/`read_bank`/`read_tensor`/`read_fused`/`read_expr` from `lib/checkpoints.poem`; `states={"path.in.config": number}` only for what no tensor shape shows and tells an entry from its twin (a rope theta) |
| `frame` / media callbacks | declarative `media.image(patch, block, mrope, resize=, mean, std, row_end, end)` keyed by part |

Keep param names (state paths) **identical** to the old package. Lanes, canonical graphs and
`.zt` names are compared by path; a rename shows up as a gate failure everywhere.

## 3. Parts, drafters, media: decision rules

1. **Part or not?** Any weights a deployment may serve without (vision tower, audio tower,
   MTP/EAGLE/DFlash heads, MLM or ColBERT heads) form a part. Declare it:
   `model(…, parts = {"vision": "tower", …})`, mapping part name to state field. Read its
   weights only through `read_*(…, part = "vision")`. An undeclared part is an open error.
2. **Drafters are an exclusive group**, weighted heads first and `self` last:
   `exclusive = [["mtp", "eagle", "dflash", "self"]]`. There is no `drafter=` knob: the first
   live member wins, so a checkpoint shipping a trained head serves it, and one shipping none
   falls back to `self` (a guest that wants no drafting does not draft). List only members the
   size has; skip `exclusive` when there is one member.
3. **`self` (self-drafting)** is a weightless part mapping to the draft KV state field. Declare
   it only when the old package keeps `draft_kv` (dense trunk ending in attention). Weightless
   parts are always live unless a knob cuts them.
4. **Two parts on one field:** `part("mtp", without = ["pre_fc", "norm"])` when one member
   is the other minus subfields (EAGLE vs MTP). This is allowed only inside one exclusive group.
5. **Two variants of one drafter for one size** (two DFlash heads): `by_part({...})` on the
   shared field, with each reader identifying its variant by `has()`. This is approved but not
   yet implemented; if your family needs it, ask the leader whether it has landed.
6. **Media** belongs to the part that consumes it: `media = {"vision": IMAGE}`. Copy patch,
   block, mrope, mean and std from the old frame code. The token count is
   `rows × (cols + row_end) + end`; set `row_end`/`end` when the model emits separator rows
   (DeepSeek-OCR: 273 = 16 × (16 + 1) + 1). No lambdas: if a resize policy is not
   expressible, stop and ask for a new `resize.*` variant.
7. **Refusals carried over:** if the old package rejects a combination (qwen35: DFlash plus
   vision), `fail(...)` in the forward under the same condition, and test it.

## 4. Readers (checkpoint formats)

- One `checkpoint(name, recognizes = lambda ckpt: has(...) and not has(...), extra = …)` per
  layout the old package reads (HF, MLX, ModelOpt, GGUF, Qwen3-Next…). Exactly one must
  recognize a given checkpoint; make the predicates mutually exclusive.
- Port reads, not tensor maps: `read_weight(b, s.layers[l].attn.q, name)`, which handles
  quantized storage through the codec. Use `read_bank` for per-expert lists,
  `read_fused(b, [gate, up], name, axis=)` for fused gate/up, and `read_tensor` for raw.
- **Name-choosing readers record both sides while probing.** If a reader picks between two
  source layouts by what exists (`kept(...)`, `has(...)`), wrap the choice:
  `probing = not b.reads_weights; if probing or A: …; if probing or not A: …`. Otherwise
  stored-dtype inference sees only one side and misses leaves.
- New wrappers in `lib/checkpoints.poem` must call `b.reads_leaf(w, names)` while probing,
  or stored dtypes go blind on them.
- Quantized codes declare their extents (`shape = w.shape` in codec reads) so the plan build
  catches a wrong-shaped checkpoint.

## 5. Groups and precisions

- Every leaf whose dtype or activation quantization can differ from its neighbours gets a
  **group label on its declarator**: `linear(…, group = "proj")`, `embed(…, group = "table")`,
  `moe(…, group = "experts", router_group = "router")`. A leaf has at most one group. Labels
  never go on `read_*`.
- Activation quantization is knob `act = {group: ActQuant}`; the gate fills it by group from
  the old deployment (`acts_by_group`). If one group would need two act settings, split it.
- `model(…, precisions = fn)`: `fn(target)` returns `{group: dtype}` for a deployment importing
  to one dtype (`weights` knob). Derive it from the old `def model` dtype logic. In qwen35:
  under FP8 the table, head, router and gdn beta/alpha stay at compute; under u4g64 the router
  is u8g64; the tower always computes. Groups absent from the map take the target.
- Leaves that must keep a fixed dtype (an f32 norm) state it on the declarator. They are then
  excluded from both inference and policy.
- Mixed-dtype releases (ModelOpt NVFP4/FP8 mixes) are **not** expressed by policy. They are
  served as stored (`Program::stored_precisions`), which is the only path for them (decision
  log).

## 6. The gate

For each old deployment, produce a row in a gate test: (old deployment name, new entry, knobs).
The harness offers:

| Function | Precisions from | Use for |
|---|---|---|
| `gate(dep, entry, ckpt, ids)` | old package, per leaf | first green: structure, parts, lanes |
| `gate_with(…, knob)` | old, then edited | negative tests (a knob that must break it) |
| `gate_as_stored(dep, entry, ckpt, ids)` | `stored_precisions(ckpt)` | every deployment whose release exists as a checkpoint layout |
| `gate_by_target(dep, entry, ckpt, ids)` | `weights` knob + `precisions(target)` | every single-dtype deployment |

It checks `same_lanes` (every lane hash), the canonical graph difference, the import
contract (with a checkpoint), media (patch/block/mrope, frames at 12 sizes, token count,
marker ids, which needs `added_tokens(...)` ids for image parts), and the plan build typing
reads over the checkpoint.

**Done means:**
1. Every old deployment of the family passes `gate` (lanes + canon), with a checkpoint
   fixture where the layout exists.
2. Every single-dtype deployment passes `gate_by_target`.
3. Every deployment whose release layout is fixtured passes `gate_as_stored`.
4. A loop test over `catalog::repository().deployments()` filtered by the family prefix
   asserts that none is skipped (pin the count).
5. The minimum negative set (§8) passes.
6. If a real release is cached (`~/.cache/pie-e2e/sources/…`), an `#[ignore]` test reads it.

## 7. Fixtures

- Synthetic checkpoints, never downloads: a `<Family>` dims struct in the harness (like
  `Qwen35`) and `<family>_checkpoint(dir, &dims, Layout)` writing sparse safetensors (zero
  bytes, real names, real shapes) through `sparse_safetensors`.
- Layouts: `Hf`, `Mlx` (bf16 MLX names), `MlxU4` (mlx-community 4-bit: U32 codes plus bf16
  `.scales`/`.biases` per 64, 8-bit for router and shared gate), `ModelOpt` (NVFP4 experts and
  shared, FP8 projections, scalar scales). Add a layout only for formats the old package
  reads.
- `qwen35_checkpoint_with(dir, c, layout, |tensors| …)` edits the tensor list for negatives.
- Use full-width dims of a real size with few layers (the gate is shape-sensitive), and a
  miniature entry when the old package has one.
- Generalising the fixture builder: the qwen35 one is family-specific. A family agent writes
  its own builder next to it in `equivalence/` (shared helpers: `Held`, `sparse_safetensors`,
  `mlx_quantized`, `modelopt_quantized`, `Scratch`). Do not fork the gate itself.
- Compiled `.zt` artifacts are not a fixture source (new-style programs refuse them until
  Phase 2b). `ztensor-cli` cannot be used from poem-compiler tests (dependency cycle).

## 8. Minimum negative tests per family

1. A wrong dimension in the entry (one width) fails the gate, naming the leaf.
2. A part served that the deployment does not serve (or the reverse) fails lanes.
3. A checkpoint missing one part's weights cuts the part; one missing half of a part errors.
4. Activation quantization differing from the deployment is caught (MoE or quantized families).
5. A quantized leaf stored at the wrong extent is caught (contract or plan build).
6. Serving a bf16 checkpoint as a quantized deployment is caught (`gate_as_stored`).
7. Legs of one weight stored at two dtypes are refused.
8. Each refusal carried over from the old package (§3.7) fires.

## 9. Serving switch (after the family is green)

Old slugs (`qwen35-d0.8b-vision-mtp-bf16-kv-bf16`) go with the old package: an entry is served
by its stem (`qwen35_d0p8b`), its parts, drafter and dtypes by knobs, and an artifact the old
package stamped is refused, naming the entry to import it again with. Until the old package
is deleted, a family is "converted, not served". It is not done for the
integration PR until the serving switch has landed for it.

## 10. Pitfalls (all real, all from qwen35)

- **Catalog vs `Source::dir`.** The catalog builds packages from `SPECS` files and their
  transitive lib loads. New entries are not in it. Tests open entries with
  `Source::dir(models())`. A test passing in one and failing in the other usually means a
  relative-load or a missing lib file.
- **Digests.** An old package digest covers exactly the lib files it loads. Editing a shared
  lib (`codec.poem`, `nn.poem`) changes those digests and makes cached `.zt` stamps warn. This
  is accepted but must be reported in the commit message and to the leader.
- **Param paths are the contract.** Keep every old state path; adding a field (like
  `tokenizer`) is fine, renaming is not.
- **The old package's own quirks win.** qwen35's old package reads MTP from `aux.` whenever
  `aux.fc.weight` exists, so it cannot read a checkpoint holding both MTP and a DFlash head.
  Split fixtures rather than "fixing" the old side; record it as a known old limitation.
- **`without`/`by_part` only inside one exclusive group.** Sharing a field otherwise is an
  open error.
- **Weightless parts are always live.** A test expecting `self` to be cut by an absent
  checkpoint is wrong; cut it with a knob.
- **Media checks run before graph checks.** A deployment the program must refuse (DFlash plus
  vision) fails in the media comparison first; test such refusals by tracing the program
  directly.
- **Vision deployments need marker ids** (`added_tokens("…_added_tokens")`) or the media check
  reports "no ids of the release's tokenizer".
- **Stored dtypes skip leaves that state their own dtype** (gdn `norm` is f32 while stored
  bf16). Do not "fix" the mismatch by stating precisions for those leaves.
- **`compile` refuses import encodes** (u4g64 etc.) for serving plans. The gate uses
  `checkpoint::plan::build::build` instead; don't call `compile` in tests.
- **FP8 codes need declared extents**, or a wrong-shaped FP8 projection slips through.
- **Counting assertions:** pin the number of deployments gated per family to the real catalog
  count. Our first attempt guessed 20; the real count was 19.
- **Starlark limits:** no lambdas in declarative resources; `getattr(c, "x", None)` for optional
  dims; dict iteration order is insertion order (it matters for `exclusive` default).

## 11. Inventory and difficulty

114 old packages, 429 model ids, 1186 deployments (catalog survey at `48bfc2ac5`). Columns:
model ids in `SPECS`, deployments, parts, drafters, distinct weight dtypes over deployments,
lines in the old file, structural features (grep-based, approximate), notes.

Grades (work size for one agent):

- **S**: dense text LM, HF only, no parts. About half a day; template for the rest.
- **M**: one extra axis: a drafter, MoE routing, an encoder/pooling head, sliding/softcap
  attention, an image encoder without an LM.
- **L**: several axes: a VLM (part + media), MoE with mixed-precision releases, MLA, several
  checkpoint formats, miniatures.
- **XL**: many sizes with vision plus several drafters and formats; split by size like qwen35.
- **B (blocked)**: needs a new-style feature that does not exist yet. These are not assignable
  until it lands:
  - audio media resource (`media.audio`) for ASR and audio-in models;
  - audio-out/TTS codec contract;
  - diffusion pipelines (latent inputs, multi-component text encoder + DiT + VAE as parts?);
  - tiktoken tokenizers (Kimi, Qwen4 are flagged XL but also wait on this);
  - GGUF readers in new style (deepseek4, gemma4, kimi_k3, qwen35/Qwen3-Next, qwen36_bonsai,
    zonos3).

Summary: S 11, M 30, L 31, XL 6 (qwen35 is in progress), B 36.

Suggested fan-out order: all S in parallel (one agent each, or one agent per 3); then M by
kind (MoE LMs, encoders, vision encoders); then L; XL one at a time with a lead agent. B waits
for its feature decision (leader).

| package | grade | kind | models | deps | parts | drafters | dtypes | lines | features | notes |
|---|---|---|---|---|---|---|---|---|---|---|
| falcon | S | dense LM | 4 | 7 | - | - | 2 | 254 | - |  |
| gpt2 | S | dense LM | 5 | 9 | - | - | 2 | 223 | - |  |
| gpt_neox | S | dense LM | 8 | 15 | - | - | 2 | 299 | - |  |
| llama | S | dense LM | 5 | 13 | - | - | 2 | 199 | - |  |
| llama2 | S | dense LM | 4 | 10 | - | - | 2 | 179 | - |  |
| mistral | S | dense LM | 3 | 7 | - | - | 2 | 200 | swa |  |
| muse_glimmer | S | dense LM | 3 | 5 | - | - | 2 | 188 | swa |  |
| nanbeige4 | S | dense LM | 2 | 2 | - | - | 1 | 168 | - |  |
| phi2 | S | dense LM | 2 | 3 | - | - | 2 | 178 | - |  |
| phi4 | S | dense LM | 3 | 8 | - | - | 2 | 246 | - |  |
| qwen25 | S | dense LM | 10 | 33 | - | - | 4 | 333 | - |  |
| glm4 | M | MoE LM | 6 | 28 | - | - | 3 | 374 | MoE | routed group + act; quant mixes via stored path |
| infix | M | MoE LM | 2 | 4 | - | - | 2 | 279 | MoE swa | routed group + act; quant mixes via stored path |
| minicpm5 | M | MoE LM | 2 | 4 | - | - | 2 | 199 | MoE | routed group + act; quant mixes via stored path |
| mixtral | M | MoE LM | 3 | 9 | - | - | 2 | 175 | MoE | routed group + act; quant mixes via stored path |
| qwen3_moe | M | MoE LM | 9 | 60 | - | - | 4 | 393 | MoE | routed group + act; quant mixes via stored path |
| gemma2 | M | dense LM | 4 | 7 | - | - | 2 | 229 | swa | local/global sliding, softcaps |
| llama3 | M | dense LM | 5 | 25 | - | mtp | 4 | 315 | - | MTP drafter part |
| qwen3 | M | dense LM | 9 | 37 | - | mtp | 5 | 412 | - | MTP drafter part |
| bart | M | enc-dec | 3 | 5 | - | - | 2 | 287 | cross | cross-attention two-stage |
| t5 | M | enc-dec | 6 | 16 | - | - | 3 | 402 | cross | cross-attention two-stage |
| bert | M | encoder | 6 | 12 | - | - | 2 | 321 | - | pooling heads; xlm_roberta/modernbert have parts |
| esm2 | M | encoder | 5 | 8 | - | - | 2 | 240 | - | pooling heads; xlm_roberta/modernbert have parts |
| esm_c | M | encoder | 3 | 5 | - | - | 2 | 207 | - | pooling heads; xlm_roberta/modernbert have parts |
| modernbert | M | encoder | 3 | 8 | mlm | - | 2 | 242 | swa | pooling heads; xlm_roberta/modernbert have parts |
| nomic_embed | M | encoder | 4 | 8 | - | - | 2 | 338 | - | pooling heads; xlm_roberta/modernbert have parts |
| qwen3_embed | M | encoder | 7 | 26 | - | - | 3 | 296 | - | pooling heads; xlm_roberta/modernbert have parts |
| xlm_roberta | M | encoder | 4 | 9 | colbert, sparse | - | 2 | 267 | - | pooling heads; xlm_roberta/modernbert have parts |
| lfm3 | M | hybrid LM | 2 | 4 | - | - | 2 | 231 | recurrent swa | short-conv recurrences |
| qwen36_bonsai | M | hybrid LM | 2 | 5 | - | - | 3 | 475 | recurrent | qwen35 trunk, ternary codec; follows qwen35 family; GGUF |
| chronos | M | time series | 5 | 9 | - | - | 2 | 387 | cross | non-token inputs |
| timesfm2 | M | time series | 3 | 5 | - | - | 2 | 325 | - | non-token inputs |
| clip | M | vision encoder | 4 | 7 | - | - | 2 | 358 | - | media.image resize variants beyond smart |
| convnext | M | vision encoder | 5 | 9 | - | - | 2 | 286 | - | media.image resize variants beyond smart |
| depth_anything2 | M | vision encoder | 4 | 7 | - | - | 2 | 406 | - | media.image resize variants beyond smart |
| dino2 | M | vision encoder | 7 | 13 | - | - | 2 | 382 | - | media.image resize variants beyond smart |
| dino3 | M | vision encoder | 5 | 9 | - | - | 2 | 326 | - | media.image resize variants beyond smart |
| owl2 | M | vision encoder | 3 | 5 | - | - | 2 | 346 | - | media.image resize variants beyond smart |
| siglip2 | M | vision encoder | 4 | 7 | - | - | 2 | 352 | - | media.image resize variants beyond smart |
| vit | M | vision encoder | 4 | 7 | - | - | 2 | 262 | - | media.image resize variants beyond smart |
| vjepa2 | M | vision encoder | 3 | 5 | - | - | 2 | 297 | - | media.image resize variants beyond smart |
| deepseek3 | L | MoE LM | 5 | 23 | - | - | 3 | 446 | MoE MLA | MLA/mixed quant releases; miniatures |
| dots3_note | L | MoE LM | 2 | 4 | - | - | 3 | 303 | MoE MLA swa | MLA/mixed quant releases; miniatures |
| ergo | L | MoE LM | 2 | 4 | - | - | 2 | 279 | MoE swa | MLA/mixed quant releases; miniatures |
| ernie5 | L | MoE LM | 2 | 6 | - | - | 4 | 511 | MoE MLA swa | MLA/mixed quant releases; miniatures |
| gigachat4 | L | MoE LM | 3 | 7 | - | - | 3 | 478 | MoE MLA recurrent | MLA/mixed quant releases; miniatures |
| glm5 | L | MoE LM | 3 | 21 | - | mtp | 4 | 481 | MoE MLA | MLA/mixed quant releases; miniatures |
| gpt_oss | L | MoE LM | 4 | 11 | - | dflash | 4 | 560 | MoE swa | DFlash drafter, mxfp4 codec, sinks |
| hunyuan4 | L | MoE LM | 2 | 10 | - | mtp | 4 | 526 | MoE MLA | MLA/mixed quant releases; miniatures |
| inkling | L | MoE LM | 4 | 9 | - | - | 2 | 416 | MoE recurrent swa | MLA/mixed quant releases; miniatures |
| inkling2 | L | MoE LM | 3 | 6 | - | - | 2 | 627 | MoE recurrent swa | MLA/mixed quant releases; miniatures |
| lfm2_moe | L | MoE LM | 3 | 4 | - | - | 2 | 286 | MoE recurrent swa | MLA/mixed quant releases; miniatures |
| mimo2 | L | MoE LM | 5 | 12 | - | - | 3 | 463 | MoE swa | MLA/mixed quant releases; miniatures |
| minimax_m2 | L | MoE LM | 3 | 15 | - | - | 3 | 206 | MoE | MLA/mixed quant releases; miniatures |
| minimax_m3 | L | MoE LM | 4 | 10 | - | - | 4 | 394 | MoE | MLA/mixed quant releases; miniatures |
| muse_spark | L | MoE LM | 3 | 11 | - | - | 4 | 320 | MoE swa | MLA/mixed quant releases; miniatures |
| llama4 | L | MoE VLM | 3 | 16 | vision | - | 2 | 494 | MoE swa mrope | vision part, chunked attention |
| pi0 | L | VLA | 2 | 6 | vision | - | 2 | 366 | mrope | vision + action flow; latent-style inputs |
| smolvla | L | VLA | 2 | 5 | vision | - | 2 | 423 | cross mrope | vision + action flow; latent-style inputs |
| florence2 | L | VLM | 3 | 9 | vision | - | 2 | 462 | cross swa mrope | vision part + media.image; unlimited_* need row_end/end |
| gemma3 | L | VLM | 5 | 21 | vision | - | 2 | 469 | swa mrope | vision part, sliding 5:1 |
| granite_docling | L | VLM | 2 | 7 | vision | mtp | 2 | 395 | mrope | vision part + media.image; unlimited_* need row_end/end |
| mistral3 | L | VLM | 4 | 14 | vision | - | 2 | 388 | swa mrope | vision part + media.image; unlimited_* need row_end/end |
| moondream2 | L | VLM | 2 | 7 | vision | - | 2 | 269 | mrope | vision part + media.image; unlimited_* need row_end/end |
| paddleocr_vl | L | VLM | 2 | 7 | vision | - | 2 | 320 | mrope | vision part + media.image; unlimited_* need row_end/end |
| qwen25_vl | L | VLM | 5 | 19 | vision | - | 2 | 420 | mrope | vision part + media.image; unlimited_* need row_end/end |
| qwen3_vl | L | VLM | 5 | 21 | vision | - | 3 | 533 | MoE mrope | vision part + media.image; unlimited_* need row_end/end |
| unlimited_ocr | L | VLM | 2 | 7 | vision | - | 2 | 351 | MoE mrope | vision part + media.image; unlimited_* need row_end/end |
| unlimited_svg | L | VLM | 2 | 6 | vision | - | 2 | 350 | MoE mrope | vision part + media.image; unlimited_* need row_end/end |
| nemotron_h | L | hybrid MoE | 8 | 17 | - | - | 4 | 607 | MoE recurrent | Mamba-2 mixers; kv e4m3 default |
| sam2 | L | vision | 5 | 9 | - | - | 2 | 706 | cross | multi-stage heads |
| vggt | L | vision | 2 | 3 | - | - | 2 | 676 | cross | multi-stage heads |
| deepseek4 | XL | MoE LM | 8 | 31 | - | dspark, mtp | 7 | 2085 | MoE MLA cross swa | MLA, mtp + dspark drafters, GGUF, 2k lines |
| kimi_k3 | XL | MoE LM | 7 | 10 | - | - | 2 | 890 | MoE MLA recurrent | MLA, tiktoken (blocked till tokenizer spec), GGUF |
| gemma4 | XL | MoE VLM | 13 | 42 | vision | dflash, eagle, mtp | 3 | 1552 | MoE swa mrope | vision, mtp/eagle/dflash, GGUF, 13 models |
| glm5_next | XL | MoE VLM | 2 | 12 | vision | mtp | 6 | 904 | MoE MLA recurrent mrope | MLA + recurrence + vision + MTP |
| qwen4 | XL | MoE VLM | 4 | 36 | vision | mtp | 5 | 1242 | MoE recurrent cross mrope | tiktoken, MTP, vision, 36 deployments |
| qwen35 | XL | hybrid MoE VLM | 23 | 99 | vision | dflash, dflash2, dspark, eagle, mtp | 5 | 1930 | MoE recurrent swa mrope codec | W8 in progress (pilot) |
| cohere_transcribe | B | audio in | 2 | 3 | - | - | 2 | 369 | cross | needs media.audio resource |
| moonshine | B | audio in | 3 | 3 | - | - | 1 | 316 | cross | needs media.audio resource |
| nemotron_asr | B | audio in | 2 | 3 | - | - | 2 | 297 | swa | needs media.audio resource |
| parakeet | B | audio in | 2 | 3 | - | - | 2 | 377 | - | needs media.audio resource |
| qwen3_asr | B | audio in | 3 | 5 | - | - | 2 | 381 | swa | needs media.audio resource |
| wav2vec2 | B | audio in | 4 | 7 | - | - | 2 | 381 | - | needs media.audio resource |
| whisper | B | audio in | 5 | 9 | - | - | 2 | 349 | cross | needs media.audio resource |
| chatterbox | B | audio out/TTS | 2 | 3 | - | - | 2 | 612 | codec | needs audio media contract; codecs |
| csm | B | audio out/TTS | 2 | 3 | - | - | 2 | 610 | MoE swa codec | needs audio media contract; codecs |
| f5_tts | B | audio out/TTS | 2 | 3 | - | - | 2 | 289 | - | needs audio media contract; codecs |
| fish_drama3 | B | audio out/TTS | 2 | 8 | audio | - | 3 | 356 | MoE recurrent codec | needs audio media contract; codecs |
| haru | B | audio out/TTS | 2 | 6 | audio | - | 2 | 449 | recurrent | needs audio media contract; codecs |
| kokoro | B | audio out/TTS | 2 | 3 | - | - | 2 | 535 | codec | needs audio media contract; codecs |
| mimi | B | audio out/TTS | 2 | 3 | - | - | 2 | 426 | swa codec | needs audio media contract; codecs |
| omnivoice | B | audio out/TTS | 2 | 5 | audio | - | 2 | 317 | codec | needs audio media contract; codecs |
| qwen3_tts | B | audio out/TTS | 3 | 7 | - | - | 3 | 672 | MoE recurrent swa codec | needs audio media contract; codecs |
| voxcpm2 | B | audio out/TTS | 2 | 3 | - | - | 2 | 329 | - | needs audio media contract; codecs |
| zonos3 | B | audio out/TTS | 2 | 6 | audio | - | 2 | 354 | MoE recurrent codec | needs audio media contract; codecs |
| flux | B | diffusion | 3 | 5 | - | - | 2 | 863 | - | latent driver inputs; multi-component (text enc/DiT/VAE) |
| flux2 | B | diffusion | 5 | 8 | - | - | 2 | 988 | - | latent driver inputs; multi-component (text enc/DiT/VAE) |
| flux3 | B | diffusion | 2 | 3 | - | - | 2 | 673 | - | latent driver inputs; multi-component (text enc/DiT/VAE) |
| hunyuan3_image | B | diffusion | 2 | 3 | - | - | 3 | 471 | MoE | latent driver inputs; multi-component (text enc/DiT/VAE) |
| hunyuan_video | B | diffusion | 2 | 3 | - | - | 2 | 817 | - | latent driver inputs; multi-component (text enc/DiT/VAE) |
| kandinsky_sr | B | diffusion | 2 | 3 | - | - | 2 | 373 | - | latent driver inputs; multi-component (text enc/DiT/VAE) |
| krea2 | B | diffusion | 2 | 3 | - | - | 2 | 703 | - | latent driver inputs; multi-component (text enc/DiT/VAE) |
| ltx2 | B | diffusion | 2 | 3 | - | - | 2 | 817 | cross swa | latent driver inputs; multi-component (text enc/DiT/VAE) |
| minimax_h3 | B | diffusion | 4 | 4 | - | - | 1 | 647 | - | latent driver inputs; multi-component (text enc/DiT/VAE) |
| p_image | B | diffusion | 2 | 3 | - | - | 2 | 801 | - | latent driver inputs; multi-component (text enc/DiT/VAE) |
| qwen_image | B | diffusion | 2 | 3 | - | - | 2 | 471 | - | latent driver inputs; multi-component (text enc/DiT/VAE) |
| sd15 | B | diffusion | 2 | 2 | - | - | 1 | 751 | - | latent driver inputs; multi-component (text enc/DiT/VAE) |
| sd35 | B | diffusion | 3 | 5 | - | - | 2 | 974 | - | latent driver inputs; multi-component (text enc/DiT/VAE) |
| sdxl | B | diffusion | 2 | 3 | - | - | 2 | 790 | - | latent driver inputs; multi-component (text enc/DiT/VAE) |
| stable_audio | B | diffusion | 2 | 3 | - | - | 2 | 433 | cross | latent driver inputs; multi-component (text enc/DiT/VAE) |
| wan2 | B | diffusion | 5 | 8 | - | - | 2 | 922 | - | latent driver inputs; multi-component (text enc/DiT/VAE) |
| z_image | B | diffusion | 2 | 3 | - | - | 2 | 822 | cross | latent driver inputs; multi-component (text enc/DiT/VAE) |
| gemma4_diffusion | B | diffusion LM | 1 | 6 | selfcond | - | 3 | 315 | MoE swa | block diffusion; selfcond part |
