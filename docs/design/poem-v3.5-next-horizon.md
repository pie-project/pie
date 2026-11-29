# Poem Next-Horizon Specification (v3.5 — Rebased on `sc/l40s-poem3` & Review-Hardened)

> [!IMPORTANT]
> **Baseline Branch (`origin/sc/l40s-poem3` @ M9e-5b-2) & Architectural Supersession Notice:**
> 1. **Actual Codebase Baseline:** Work targets **`sc/l40s-poem3`** (not `main`), where Poem 3.0 Phases 0–4 and M5–M9e-5b-2 are **already landed**: `Operation::Fused` is deleted; IR vocabulary is reduced from **131 → 101** variants (100% of Class A, A′, and B bespoke ops lowered to pure algebraic math + Covers); `Cover` (`crates/poem-ir/src/cover.rs`), `.piepack` (`crates/poem-ir/src/pack.rs`, `crates/poem/src/pack_star.rs`), `TensorRecipe` + `blobs.rs`, `poem-exec/{reload,sanitize,profile,adapter}.rs`, step-boundary `Shell::reload_piepack`, `ops.ssm.mix_lanes`, generalized TP `Rule::ReduceSum`, `models/lib/norm.poem` canonical RMSNorm helpers, and `O(V)` arena/cover-matcher optimizations are live.
> 2. **Intentional Supersession of v2 §4.1:** Poem v2 (`sc/l40s-poem3` today) runs PQ-Tree seriation *before* `.piepack` `Cover` attachment ("pack-blind seriation"). Pillar 1 below **intentionally supersedes that assumption**, lifting `.piepack` `RegimeSplit` predicate discovery *ahead* of `classes` and PQ-Tree seriation so `.poem` can drop `ops.ssm.mix_lanes`, `Attn::Decode`/`Prefill`, and `*Chunked` splits.
> 3. **Zero Blocking Dependency on Distributed `Rev 6`:** Phases `N0`–`N5` operate strictly on `sc/l40s-poem3`'s single-node / existing `--tp` & `--ep` runtime (`ep::Quiet::meet`). Multi-stage PP `seriate_global` and background shadow hot-swap are isolated in **§8 (Post-Rev6 Appendix)**. This spec lives in `docs/design/` so invariants never depend on local scratch paths.

---

## 1. The Design Constitution: *Explicit Semantics, Implicit Schedule*

> **Axiom of Two-Stage Separation & Specification-Preserving Realization:**
> *Everything that defines or approximates the mathematical function $f(x, \text{state}, \text{banks}) \mapsto (y, \text{state}')$—including quantization projections, orthogonal rotations, PEFT adapters, configuration schemas, and custom prompt/schedule hooks—MUST be expressed in Stage 0 (`.poem` + `lib/schemes/*.poem`) and staged into a 100% monomorphic `poem-ir::Trace`. Everything in `poem-compiler` and `.piepack` MUST preserve the Trace's operator specification (up to floating-point associativity across reductions) and exist solely to map `poem-ir` onto hardware kernels, page tables, or DMA pipelines.*

| Concern | **Explicit in Stage 0 `.poem` (100% Programmable)** | **Retired from `sc/l40s-poem3` (Actual Symbols Only)** |
| :--- | :--- | :--- |
| **Authoring & Schemas** | Strict `declare` (`s = struct(...)`) + `def forward(...)` via `module(s, forward)`, hierarchical `schema(...)`, declarative `LENSES`, `ragged_axis`, `mounts`, `ops.custom` | Closed `DEPLOYMENTS` (`models/qwen_3.poem`), `struct Deploy` (`crates/poem/src/star/run.rs`) & hyphen parser, imperative `def formats(m)` loops, fixed `RowAxis` (`crates/poem-ir/src/value.rs`), Rust `ScheduleKind` (`crates/poem/src/generative.rs`) / `PUBLISHED` (`crates/poem/src/star/manifest.rs`) |
| **Quantization & Rotations** | Deferred Stage-0 closures (`linear`, `expert_bank`, `embed`) from `lib/schemes/*.poem` (`fp8_block128`, `nvfp4`, `bonsai`, `awq`); 0 quant flags in model files | Compound `Dtype`s (`e4m3tile128a8`, `nvfp4a4`), `Weight.act` / `Weight.turn` (`crates/poem/src/declare.rs`), `qwen_3.poem` `if bonsai`/`if fp8`, 3-pass `gather.rs` FWHT |
| **Multi-Slot Banks (MoE & PEFT)** | `Def::Bank` (`CleanBacked` multi-slot MoE experts & LoRA/DoRA/Steering bundles; static `Def::Weight` stays untouched!) + `Linear::MatmulIndexed` + `with_lora` | Separate `Linear::LoraCorrect` (`crates/poem-ir/src/ops/linear.rs`) vs. `Linear::MoeMatmulSelect`, fixed `max_adapters` ceiling |
| **Attention & Windowed State** | Custom `mask`, `sink`, selective `score_capture`, `WindowState.chunk(x, width=B)` (`Ratio(1, B)`) + unified `kv.append`, `ops.broadcast_lanes` | Manual `write_page`/`write_offset`/`request_of_token` in `.poem` (`CacheGeometry` stays in `Shard` HBM!); `.poem`-visible `Attn::plan_prefill`/`plan_decode` & `crates/engine-cuda/src/grouped_decode.rs` |
| **Batch Regimes & Hoisting** | Model-semantic guards (`has(media)`, `denoise` vs. `encode`, `has(lora)`); final readout slice `y[inputs.readout_rows()]` | `fact.single_token()`, `ops.ssm.mix_lanes` (landed in M9a), `Attn::Decode` vs. `Prefill`, `*Step` vs. `*Chunked`, `inputs.readout_attention()`, `inputs.route_hints()` |
| **Shapes, Norms & Contractions** | Contiguous `[AxisId, StaticDims...]`, zero-copy `reshape`, diagnostic-reported `slice`/`transpose`, pure-math RMSNorm via canonical `models/lib/norm.poem` helpers (`rmsnorm*` lowered to M9b primitives + `fused.rmsnorm*` Covers), `ops.einsum` | 2D manual flattening ceremony, bespoke `mla_absorb_q`/`out` helpers, direct per-model ad-hoc RMSNorm formulas outside `models/lib/norm.poem` |

---

## 2. Pillar 1: Single-Device `RegimeSplit` via `Guard + Def::Merge` Desugaring

Rather than modifying `Region.nodes: Range<u32>`, `region_of[node]`, or `FallbackRow` keys across `arena.rs`/`stream.rs`/`check.rs`, backend regime splits reuse `poem-compiler`'s **existing `Guard + Def::Merge` machinery**:

1. **Pass-Entry Regime Grammar & `ScalarAxis` Cutpoints (Excluding `kv_len`):**
   * `.piepack` `RegimeSplit` predicates reference strictly pass-entry query geometry and request flags (`lane.tokens`, `lane.scores`, `lane.drafts`, `lane.fresh`, `lane.has(...)`, `lane.switch(...)`). `lane.kv_len` is excluded so mixed-`kv_len` decode batches never trigger `sealed_declines` CUDA Graph misses (handled in-place by `PlanDecode` tile splitting).
   * Ordered thresholds on `lane.tokens` (e.g., `== 1`, `> 1`) register in `Facts` as a **partitioned `ScalarAxis { field, cutpoints }`** ($K + 1$ mutually exclusive states, never $2^K$ orthogonal bits in `classes.rs`), with a hard cap on distinct cutpoints per compile (`<= 4` intervals across all active packs) to bound `ClassTable` cardinality well below `MAX_CLASSES = 256`.
2. **Pre-Analysis Desugaring to `Guard + Def::Merge` + Mandatory Unsplit Fallback:**
   * Before `analysis::analyze(trace)`, any canonical op (`ops.scan.gated_delta`, `ops.attn.paged`) matched by a `.piepack` `RegimeSplit` expands into $K$ guarded arm nodes (`g_k = node_guard & arm_regime_k`) merged by a standard **`Def::Merge`**.
   * **Zero Core Compiler Surgery:** `arena.rs` (`fold_merges` `Share::MergeArm`) already coalesces all arms into **one shared `Placement::Arena` buffer (`0 B` copy/overhead)**; `stream.rs` already exempts disjoint-mask row conflicts and resolves dependencies through `Def::Merge`; `lowering.rs` (`switch_groups`) already lowers exclusive arms to `Switch`/`If`; and `FallbackRow` keeps its per-node keying untouched!
   * **Mandatory Whole-Batch Realization Invariant:** Every `RegimeSplit` entry in a `.piepack` MUST include a regime-free whole-batch realization (validated at `.piepack` load time) so if the PQ-Tree withdraws a regime split on a heterogeneous batch, the unsplit realization executes mixed rows safely.
   * **Decode-Only `Arena` Rungs & RS Replay Consistency:** `arena_ladder` adds decode-only rungs (`active_classes ⊆ decoding`) that skip buffers live only in chunked arms (`0 B` decode arena for chunked intermediates), and both forward and RS replay (`census.rs` `poem_ir::gdn_gates_of` on `sc/l40s-poem3`) share the **exact same** `ba -> (g, beta)` realization so replayed trajectories never drift numerically.
3. **Declarative `PrepareSpec` on `.piepack` Arms:**
   * Regime arms declare `prepare: Option<PrepareSpec>` (e.g., `@cuda.attn_plan_decode` for `lane.tokens == 1 && q_heads / kv_heads < 8 && !scores`, `@cuda.attn_plan_prefill` otherwise—retiring `crates/engine-cuda/src/grouped_decode.rs`), hoisted and deduplicated into `Phase::Prepare` `ScheduleSeat`s.

---

## 3. Pillar 2: Multi-Slot `Def::Bank` for Streamed MoE & PEFT (`Def::Weight` Preserved)

Static model weights remain **`Def::Weight` + `Linear::Matmul`** (leaving `pack.rs`, `tile.rs`, and trunk sharding 100% untouched). Multi-slot indexed collections—streamed Tier-2 MoE experts and dynamic Multi-LoRA/DoRA/Steering bundles (building on `sc/l40s-poem3`'s `crates/poem-exec/src/adapter.rs` and `moe::select_gemv`)—unify into **`Def::Bank` + `Linear::MatmulIndexed(x, bank, slot_ids)`**:

1. **Compared Against Live `LoraCorrect` + `max_adapters`:**
   * Current `LoraCorrect` pre-carves fixed `max_adapters` VRAM slabs limited to 6 hardcoded `Site`s (`Q, K, V, O, GateUp, Down`). `Def::Bank` generalizes to arbitrary `.poem`-programmable adapters (LoRA, pre-factored DoRA `scaled_m`, VeRA, IA³, Steering, $K$-way stacked `slot_ids: [Lanes, K]`) backed by `UnpinMode::CleanBacked` Chunk-Pool pages (`1` `bundle_id: i32`/lane in `StepControl`, `1` `Fact` bit per bundle port, excluded from `RsStore` zeroing/CoW).
2. **Zero-Launch Skip & Step-Latency Gate:**
   * `Prologue` compacts active `(slot_id, active_rank, token_indices, seg_indptr)` segments per site; **when `active_tokens == 0` or `site_active_rank == 0` at a site, dispatch skips the launch completely (`0` empty kernel launches across 1,120 sites)**, gated by `< 2%` end-to-end ITL overhead vs. unadapted trunk when `has(lora)` is active on a subset of lanes.

---

## 4. Pillar 3: Contiguous Rank-N Tensors, Pure-Math Norms + Canonical `.poem` Helpers, Hoisting & Windowed State

1. **Honest View Diagnostics, Pure-Math RMSNorm + `.poem` Helper + Cover Invariant, & Strict `ops.einsum`:**
   * `Ty::Tensor` carries `[AxisId, SmallVec<[u32; 4]>]` (`chain.rs`/`anchor.rs` match `(shape[0], prod(shape[1..]))`). Only `ops.reshape` is a zero-copy `Arena` alias; `ops.slice` and `ops.transpose` fold into `Region`/`Anchored` when `16B`-aligned and within `MAX_SPAN`, and otherwise materialize via the `Region` floor **while emitting a structured `CompileReport::MaterializedView` diagnostic** (with `--deny-unfused-views` available in CI).
   * **Pure-Math RMSNorm + `.poem` Helper + Cover:** Retains M9e-5b-2's pure-math lowering of all RMSNorm variants (`Row`/`Head`/`Group` × `None`/`Scale`/`PlusOne` and gated norms) into M9b primitives (`Cast`, `Binary`, `Reduce`, `Fill`, `Unary(Rsqrt)`) with generalized TP `Rule::ReduceSum` (zero `Elemwise::Rmsnorm` IR op). To eliminate decompose-then-rematch fragility across models, **every model MUST invoke RMSNorm strictly through the canonical helpers in `models/lib/norm.poem`** (`rmsnorm`, `rmsnorm_plus_one`, `rmsnorm_per_head`, `rmsnorm_per_head_plus_one`, `rmsnorm_no_scale`, `rmsnorm_grouped_plus_one`, `rmsnorm_gated`, `rmsnorm_gated_by`), fixing one canonical algebraic form in a single file. CI enforces two hard gates:
     1. Zero direct `ops.elemwise.rmsnorm*` calls outside `models/lib/norm.poem`, and
     2. `every_catalog_rmsnorm_site_is_covered_on_cuda` verifies that **100% of RMSNorm sites across every catalog model** are claimed by a CUDA `fused.rmsnorm*` Cover (e.g., `fused.rmsnorm`, `fused.residual_add_rmsnorm`, `fused.norm_rope_pair`, `fused.hc_*`, `fused.res_blend_rmsnorm`, `fused.qkv_*`, `fused.mla_latents*`, `fused.norm_gate`, `fused.rmsnorm_gated`) keeping `1.0 + f32(w)` in-kernel with zero uncovered fallthroughs.
   * `ops.einsum` lowers strictly to `Linear::Matmul` (`B = ∅`) or `Linear::BatchedMatmul` (`B != ∅`, sharded via `Rule::Heads`); **any other contraction pattern returns an immediate `Rejection` at trace time**.
2. **Guard-Cloned `Attn::PagedReadout` & Post-Shard MoE Prefetch:**
   * Tail `readout_rows()` hoisting clones stateless suffixes onto `g_ro = arm_guard & ~has(Mask) & ~scores` (`Attn::PagedReadout(causal)`, lowered via 1-token ragged prefill respecting `(readout_pos, readout_lane)` causal/window bounds), slicing `Dim::Readouts` via `readout_indptr`.
   * Retires `inputs.route_hints()` (`LB-1`) and synthesizes MoE `prefetch` strictly on Tier-2 streamed `Def::Bank`s (`RouteScore::Hash` hoisted at 0 FLOPs).
3. **`WindowState.chunk` + `kv.append`:** Cross-rate KV pools (`deepseek_v4`, `glm_5_next`, `qwen_4`) and 3D VAE caches (`wan_2`) compose `window_state.chunk(x, width = B)` (yielding `Dim::Ragged { axis, scale: Ratio(1, B) }`) with standard `kv.append`, retaining `CacheGeometry.{write_page, write_offset}` in `Shard` HBM.

---

## 5. Pillar 4: Stage-0 `module(s, forward)` Convention, Schemes & Zero-Cliff Weight Gate

1. **Deferred Path-Bound Instantiation & Canonical Aliasing (`module(s, forward)` + `LENSES`):**
   * **Stage-Enforced Purity:** Constructors (`weight`, `linear`, `expert_bank`, `embed`, `state`) are legal **only** inside `declare`; `ops.*` are legal **only** inside `forward`. Reusable blocks build `s = struct(...)`, define `def forward(...):`, and return `module(s, forward)`.
   * **Deferred Resolution (`DeferredLeaf`):** Because `linear(in_dim, out_dim)` is evaluated *before* its enclosing `struct`s assign its path, `linear`/`state` return `DeferredLeaf` descriptors that materialize during `paths::named` (`crates/poem/src/star/paths.rs`)'s pre-order tree walk once the full path (`"layers.0.attn.q"`) is known, resolving its scheme from `(CheckpointManifest, resolved_cfg)`.
   * **Canonical Multi-Path Aliasing:** The **first pre-order visit** in `paths::named` owns an object's canonical path (`"embed"`, `"layers.19.attn.kv"` for `gemma_4` shared KV); subsequent visits by object identity record `AliasOf(canonical_path)` (`m.embed.as_linear()` shares `"embed"`'s `ParamId` with zero duplicate storage).
2. **3 New Floor Atoms + Zero-Cliff Weight Materialization Gate + Provenance `CoverHint`:**
   * Since `Hadamard` is already lowered via M9b on `sc/l40s-poem3` (`4cd4c25ce`), only **3 floor atoms** (`bit.unpack`, codebook LUT `gather`, IEEE/OCP minifloat casts `e4m3`/`e5m2`/`e2m1`/`ue8m0`) are added to `poem-ir` and `kernels-ir::Region` (including `kernels-cerebras`).
   * **Hard Zero-Cliff Invariant (No Per-`Fire` Weight Unpacking):** Any subgraph depending solely on `Def::Weight`/`Def::Bank` MUST either **(a) be claimed inside a `.piepack` `Cover`** (fused quantized GEMM, optionally with load-time `[cover.prepack]` swizzling cached in `blobs.rs`) OR **(b) be constant-evaluated once at load time** (permitted automatically for embeddings/norms, and for projections *only* when `--allow-weight-expand` is set and fits HBM). **Falling through to unpack weights into the per-`Fire` `Arena` is unconditionally a compile-time `Rejection`!**
   * **Provenance `CoverHint` + Structural Verification:** Scheme `module`s attach a `CoverHint(role)` tag to their emitted span so `.piepack` anchors candidates in $O(1)$ (and reports pinpoint miss diagnostics if an expected fast-path `Cover` fails structural verification).

---

## 6. Pillar 5: Hierarchical `schema(...)`, Named `AxisId` & Fast-Path Host Hooks

1. **Single Hierarchical `schema(...)` + `instantiate`:** Root models and leaf primitives (`linear.scheme`, `kv.dtype`) declare typed `schema(...)`s resolved from one path-glob override map via `Package::instantiate(...) -> Result<InstantiatedPackage, Rejection>` (retiring `DEPLOYMENTS` and `struct Deploy` hyphen strings).
2. **Named `AxisId(u8)` (`MAX_RAGGED_AXES = 8`):** Replaces fixed `RowAxis = [Tokens, Patches, Voxels]` in `Copy` `PerAxis<T>` with model-declared `ragged_axis("audio")`.
3. **Hybrid `chat-template` Fast Path + Starlark Hooks, `mounts`, & Derived `ops.custom`:**
   * Declarative `template(...)` definitions continue compiling to the native Rust **`chat-template` fast path (`0` per-request Starlark overhead)**; Starlark `render_chat` is invoked *only* when a package defines a custom hook not expressible declaratively.
   * Subtree `mounts` replace `PUBLISHED`; `ops.custom(symbol, inputs, *, ref_body, effects)` **derives sharding rules automatically by analyzing `ref_body`** (eliminating redundant/unverified manual `shard_rule` annotations) and falls back to `ref_body` when unclaimed.

---

## 7. Verification of `LB-1`–`LB-5` & Rigorous Parity Definitions

* **Code-Verified `LB-1`–`LB-5` Status (Reproduce with Failing Tests First in `N0`):**
  * **`LB-1` (`crates/poem/src/forward.rs:395`):** `route_hints()` returns `self.rec.platform() != Platform::Cuda`, intentionally written when non-CUDA streamed experts. Today **every** non-CUDA GPU backend ignores `hint` (`engine-metal`, `engine-xla`, `engine-gpu`, `hip`), wasting a full router GEMM + 20-iter Sinkhorn per step, while `crates/engine-cpu/src/forward.rs` matches **only `hint: None`**, causing `MoeRoute` to fail on CPU.
  * **`LB-2` (`crates/kernels-cuda/src/attn/mla/expand.rs:126-130`):** `ctx.scratch_stream` calls `jit::device::take` (`crates/kernels-cuda/src/jit/device.rs:160`), which returns `Fault::Unplaced` converted by `.at(op)` into `Error::Backend { detail: "... bytes asked, ... laid" }`. `expand.rs:127` still checks the obsolete pre-`Slabs::place` string `detail.contains("cudaErrorMemoryAllocation growing")`, so oversized MLA expansion aborts `Fire` instead of returning `Ok(None)` to fall back to absorbed MLA. Fix: preserve `is_unplaced` on `kernels_cuda::Error`.
  * **`LB-3`–`LB-5`:** `kv_append_fp8_per_tensor` (`kv_append.cu:96`) deriving write offsets from `kv_last_page_lens` instead of `(write_page, write_offset)`; `lora.rs:88` ignoring `segments` on `Fallback::Grouped`; Metal `api.rs:1848` dropping `Readout::Rows` & CUDA `run.rs` `Dim::Readouts` window slicing.
* **Parity Gate Definitions:**
  1. **Syntax-Only Refactors (`N2`):** **100% identical `Trace` & `ModelContract` SHA-256 digest** across all 29 `.poem` packages (zero kernel re-execution needed).
  2. **Same-Kernel Compiler Refactors (`N1`):** **Per-backend before-vs-after bitwise parity** on fixed inputs (never cross-backend bitwise comparison).
  3. **Cross-Realization / Regime Splits (`N4`):** Top-1 greedy token agreement + logit cosine similarity $\ge 0.9995$ against unsplit reference within each backend.

---

## 8. Decoupled Rollout Plan on `sc/l40s-poem3` (Plus Post-Rev6 Appendix)

| Phase | Narrow, Independently Testable Scope on `sc/l40s-poem3` | Hard Exit Gate |
| :--- | :--- | :--- |
| **Phase N0: Reproduce & Fix `LB-1`–`LB-5`** | Write failing regression tests first for `LB-1`–`LB-5`, then fix `route_hints()`, `Error::is_unplaced()` in `mla/expand.rs`, `kv_append.cu`, `lora.rs`, and Metal/CUDA `Readout::Rows`. | All 5 failing tests turn green; `engine-cpu` runs `deepseek_v4` & `glm_5_next` cleanly. |
| **Phase N1: Rank-N Tensors & Strict `einsum`** | Generalize `Ty::Tensor` + `(shape[0], prod(shape[1..]))` in `chain.rs`/`anchor.rs`; add zero-copy `Reshape`, `MaterializedView`-reported `Slice`/`Transpose`, and strict 2-form `ops.einsum` (`Matmul`/`BatchedMatmul`). | `0 B` Arena delta; **per-backend before/after bitwise parity** across all 7 backends; `0` unreported view copies on existing catalog. |
| **Phase N2: `.poem` Syntax Migration (`module` + `LENSES`)** | Land `DeferredLeaf` `paths::named` resolution, canonical multi-path aliasing, `module(s, forward)`, and declarative `LENSES`; migrate all 29 `.poem` files **without changing `Trace` semantics**. | **100% identical `Trace` & `ModelContract` digests** before vs. after across every catalog deployment; `.poem` LOC reduced `>40%`. |
| **Phase N3: Stage-0 Schemes, 3 Floor Atoms & Zero-Cliff Gate** | Add 3 floor atoms (`bit.unpack`, LUT `gather`, minifloat casts); land `lib/schemes/*.poem`, `CoverHint`, pure CSE, load-time weight constant evaluation, and **Zero-Per-Fire-Weight-Materialization `Rejection` gate**; unify `qwen36-27b-bonsai` into `qwen36-27b`. | Uncovered weight-unpacking projection triggers deterministic `Rejection`; `qwen36-27b-bonsai` runs with `0` runtime `embed` FWHT passes & clean `TP=2/4`. |
| **Phase N4: Single-Device `RegimeSplit` (`Def::Merge` Desugaring)** | Lift `.piepack` `RegimeSplit` discovery ahead of `classes` (`ScalarAxis` `<= 4` intervals, excluding `kv_len`), desugar to `Guard + Def::Merge` (mandatory whole-batch fallback), add decode-only `Arena` rungs + `PrepareSpec`; retire `mix_lanes`, `Attn::Decode`/`Prefill`, `*Chunked`, `grouped_decode.rs`. | `0 B` decode Arena for chunked intermediates; `0` `sealed_declines` Graph misses; greedy/cosine parity $\ge 0.9995$ & $\pm 1\%$ throughput vs. `sc/l40s-poem3` baseline. |
| **Phase N5: Multi-Slot `Def::Bank`, `PagedReadout` & Open `instantiate`** | Unify MoE & PEFT into `Def::Bank` + `MatmulIndexed` (`Def::Weight` untouched, `0` launches on inactive sites); land `Attn::PagedReadout`, `WindowState.chunk`, hierarchical `schema(...)` + `instantiate`, `AxisId(u8)`, `mounts`, and `ref_body`-derived `ops.custom`. | `< 2%` ITL overhead across 1,120 LoRA sites vs. trunk (outperforming fixed `max_adapters` VRAM); all 29 packages instantiate with `0` `DEPLOYMENTS` lists. |
| **Appendix (Post-Distributed `Rev 6` Only)** | **(A) Multi-Stage `seriate_global`:** Cross-stage normalized `withdrawal_ratio` PQ-Tree after `Rev 6` lands. **(B) Background Hot-Swap (if needed beyond `sc/l40s-poem3`'s live step-boundary `Shell::reload_piepack`):** Reuses `ep::Quiet::meet` (`ep.rs:52`) with explicit `Arena_headroom` cap and honest lock-jitter bound `max(0, t_cu_inst - t_step)`. | Evaluated only after Distributed `Rev 6` merges onto `sc/l40s-poem3`. |
