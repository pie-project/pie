# Where the checkpoint responsibilities belong

[Weights contract](src/lib.rs) · [Workspace](../../README.md) · [Existing implementation](../../../crates/checkpoint/src/lib.rs) · [Existing tests](../../../crates/checkpoint/tests/checkpoint/)

This is a review of Pie `afa2f16` against the current draft. The owner column
is a proposal. A link to a draft describes its intended boundary. It does
not establish implementation coverage.

**Keep weight compilation independently reusable.** The [contract](src/algebra.rs),
[optimizer](src/compile.rs), [validator](src/validate.rs) and [load sequence](src/execute.rs)
stay together in `weights`. The table describes Pie serving unless it
explicitly mentions import or standalone use. Converters can author
numerical transforms. Pie admits only value-preserving materialization.

Start with the [three reproduced cases](#reproduced-cases). They show
why source integrity, destination compatibility and model identity
need separate checks.

| Decision | Owner | Reason |
| --- | --- | --- |
| What does this release mean? | [Import recipes](../../tools/importer/README.md) in `importers/*.star`, run by `tools/importer` | Two releases can use the same packing with different numerical conventions. |
| Which bytes and types did the publisher declare? | [ztensor](../ztensor/src/lib.rs) and [ztensor-compat](../ztensor-compat/src/lib.rs) for foreign or legacy inputs | Every reader needs the same interpretation and verification rules. |
| What does the model require? | [model](../model/README.md) with its optional [Poem frontend](../model/src/poem/mod.rs) and [tensor-ir](../tensor-ir/src/lib.rs) | The same artifact can supply several definitions. |
| Which pieces go to this rank? | [compiler](../compiler/src/lib.rs) proposes, [validator](../validator/src/lib.rs) checks | The decision depends on the graph and topology. Compiler lowering assigns slots and layouts. |
| How can these pieces be delivered? | [weights](src/lib.rs) using [tensor](../tensor/src/parameter.rs), [command](../command/README.md) and optional `ztensor` | Only the reader needs file ranges, block boundaries and temporary storage for a repack. |
| When is a copy usable or reclaimable? | [shard](../shard/src/storage.rs) and [device](../device/src/lib.rs) | Successful verification can precede completion of an asynchronous upload. |

The [PACT coverage map](pact.md) tracks the standalone contract and regression cases.
The core uses `dtype` and `tensor`. An optional `ztensor` adapter implements
the same source contract that a trainer or another file reader can supply.
No second parameter manifest or dependency on the graph compiler is needed.

## A case that crosses the boundary

Consider one parameter with 16 rows, made of Q, K and V with 8, 4 and 4
rows respectively. With two ranks and an equal split of each segment,
rank 1 needs the following assembly. Intervals are half open.

| Source rows | Destination rows in the same slot |
| --- | --- |
| Q [4, 8) | [0, 4) |
| K [10, 12) | [4, 6) |
| V [14, 16) | [6, 8) |

The [compiler](../compiler/src/lib.rs) proposes these pieces together
as one [logical projection](../tensor/src/parameter.rs). Each original slice carries
its own destination window. The graph validator checks order, replication
and explicit zero fills. The compiler chooses layout and physical padding. The shard groups slots into one preservation contract.
The weight planner sees every piece and can coalesce reads across outputs.
The standalone library can also express the partition directly in its
algebra when another caller has not already projected the rank.

A group can cross a cut. Project factors from the original coordinates,
including any shared scale. If the destination cannot express those
groups, choose a supported layout or reject the request. Requantizing
the boundary would change the model.

## 1. Finding inputs and describing a release

| Behavior in Pie | Proposed owner and disposition |
| --- | --- |
| [Feature gates](../../../crates/checkpoint/Cargo.toml), artifact detection, version errors and conversion advice in [serve](../../../crates/checkpoint/src/file/serve.rs#L769) | Keep serving on canonical `.zt`. Route old versions and foreign files to explicit import. `ztensor` reports specific version, corruption and unsupported errors. The application supplies remediation. |
| [Directory selection](../../../crates/checkpoint/src/file/read.rs) and [snapshot opening](../../../crates/checkpoint/src/file/snapshot.rs) admit a file, folder, named alternatives, multiple roots and specialized `.zt` files | Move discovery and precedence to the import tool or application. Record the chosen inputs once. Retire divergent directory scans on load. Never silently switch to another source after a selected input fails. |
| Safetensors indexes, whole-file duplicates, an index naming the whole file as a shard, stray bad indexes, unindexed sidecars, codec folders, unrelated statistics | `ztensor-compat` parses the selected format and index. The import tool selects duplicates and extras. Preserve the tested whole-file choice for an irrelevant broken index. Fail a required broken index. |
| Split GGUF opened from any part, sibling enumeration, declared part and total tensor counts | Tool resolves siblings. `ztensor-compat` checks ordering, counts and completeness. Keep missing, duplicate and mismatched parts distinguishable. |
| Torch archives and standalone tensors, repeated names under file stems, ordered file alternatives, NPZ, pickle, HDF5 and ONNX readers | Keep enabled readers in `ztensor-compat`. Put release naming in the import recipe. A feature flag alone does not establish end-to-end support. |
| [Diffusers](../../../crates/checkpoint/src/file/diffusers.rs) standard and modular indexes, nested components, weightless entries, local indexes, loose parts, config collection, prefixes and root coexistence | Import recipe selects components and namespaces. The tool opens only selected resources. Preserve a normal root checkpoint beside a pipeline index. |
| [Snapshot sidecars](../../../crates/checkpoint/src/file/snapshot.rs#L215), model, generation and preprocessor configuration, chat templates, Python infinity and NaN literals, JSON to CBOR | Normalize legacy data on import, including quoted strings. The application resolves paths and template choices. Keep model data separate from engine settings. |
| [Metadata, Attributes, Sources](../../../crates/checkpoint/src/file.rs), file and tensor IDs, typed scalars, aggregate markers, architecture lookup, JSON projection, grouped and profiled entries | `ztensor` preserves metadata and typed headers for each root. `ztensor-compat` extracts source attributes. Keep lossy summaries in inspection tools. `weights::Reader::compose` handles explicit selection, prefixing, renaming, primary precedence and ambiguous supplements. |
| [Plane lookup](../../../crates/checkpoint/src/file/zt.rs), shape, code and factor descriptions, suffix lookup, explicit and inferred FP8 companions, [format catalog](../../../crates/checkpoint/src/file/formats.rs) | Interpret legacy spellings and heuristics during import. Preserve full factor paths in the canonical header. `weights` checks selected types. Never infer absent parameters from a catalog that omitted unknown formats. Preserve opaque data separately. |
| [Model and driver pointers](../../../crates/checkpoint/src/file/serve.rs#L19), scalar model arguments, arbitrary driver arguments, [vocabulary tables](../../../crates/artifact/src/tokenizers.rs) and [named profiles](../../../crates/server/src/weights.rs#L26) | `model` checks the supplied definition and model inputs. The application resolves trusted code and routes. [Tokenizer](../tokenizer/audit.md) checks each set independently. Import resolves roles and ID shifts. Grammar binds the exact decoder. Store each table as an ordinary named weight. Check grants and version on every access. Only explicit graph parameters participate in computation. Metadata alone grants no execution rights. |
| [Artifact identity](../../../crates/checkpoint/src/file/zt.rs) and [state reuse](../../../crates/server/src/weights.rs#L63) | `ztensor` describes content. `model` binds the effective graph, selected parameters, types and versions to model identity. `state` describes compatibility and `runtime` enforces reuse. Retire model-name fallback when identity is missing. Physical repacking alone preserves values. |

**Draft gaps.** [Compatibility input](../ztensor-compat/src/lib.rs)
takes one source for ordinary inspection. Specify how selected split inputs
and external data are resolved. [Model binding](../model/README.md)
derives identity from the graph and bound versions. Verify same-name
worker replacements and independent grants against the [two-tokenizer case](../../../crates/server/src/weights.rs#L305).
Full service integration remains pending.

## 2. Types, codecs and numerical transformations

[QuantScheme](../../../crates/checkpoint/src/types.rs#L45) mixes 31 variants covering source formats,
logical types and conversion choices. [Term conversion](../../../crates/checkpoint/src/term.rs)
sometimes picks the first matching foreign layout. A type can describe
several packings. Use structural equality and keep layout explicit.

| Behavior in Pie | Proposed owner and disposition |
| --- | --- |
| Scalar width, signed and unsigned fields, ternary codes, recursive gains, zero before scaling, bias after scaling, group and channel axes | [dtype](../dtype/src/lib.rs) owns canonical algebra and grammar. [tensor](../tensor/src/layout.rs) checks concrete geometry, group origins, factor paths, packed sizes and alignment. Retire implicit BF16, group and bit defaults at the canonical boundary. Keep legacy labels for import and diagnostics only. |
| [GGUF decoding](../../../crates/checkpoint/src/executor/walk.rs#L538), block strides, signs, lookup tables and [IQ grids](../../../crates/checkpoint/src/executor/iq_grid.rs) | `ztensor-compat` interprets Q4_0/1, Q5_0/1, Q8_0, Q2_K through Q6_K, IQ4_NL/XS, IQ2_XXS/XS/S, IQ3_XXS/S, GGUF MXFP4, PTQ1_0 and TQ1_0. Keep IQ2/3 import-only. Unsupported representations require explicit import conversion or refusal. |
| [Q4_0 and Q8_0 splits](../../../crates/checkpoint/src/codec/gguf_split.rs) preserve signed codes and F16 gains. Q4_1 and Q4_K splits round factors to BF16 | Decode all four in compatibility code. The recipe selects the output representation. Rounding belongs exclusively to conversion. A serving repack must preserve the exact canonical type, codes and factors. |
| [TQ1_0](../../../crates/checkpoint/src/codec/tq1_0.rs) to two [PTQ1_0](../../../crates/checkpoint/src/codec/ptq1_0.rs) blocks, staged trits and [fixture](../../../crates/checkpoint/src/codec/ptq1_0_fixture.rs) | Keep the exact transcode at import because the group changes from 256 to 128. The staged 28-byte layout differs from dense `g128_t3_f16_n`. Verify trit order and scale position even when sizes match. |
| AWQ and GPTQ packed words, nibble order, transposed codes, unpacked zeros and [version rules](../../../crates/poem/src/import/int4.rs#L220) | Compatibility code unpacks fields. Import applies the source convention, including GPTQ v1 stored zero plus one versus v2 direct zero. Preserve offset-binary I4 and I8 signed meaning. |
| [MLX affine](../../../crates/checkpoint/src/codec/mlx.rs), symmetric INT8, offset-binary formats, row and range encoding, affine widening and reblocking | The import tool implements conversion and [row processing](../../../crates/checkpoint/src/codec/rows.rs). Recipes select precision and rounding. Keep the difference between readable, encodable and executable types explicit. Reject unsupported asymmetric INT8 paths. |
| [E4M3](../../../crates/checkpoint/src/codec/fp8.rs) bare, tensor, row and block gains, [E8M0](../../../crates/checkpoint/src/codec/e8m0.rs), [MXFP8](../../../crates/checkpoint/src/codec/mxfp8.rs), [MXFP4](../../../crates/checkpoint/src/codec/mxfp4.rs), [NVFP4](../../../crates/checkpoint/src/codec/nvfp4.rs) | Import resolves scale orientation, inverse scales, per-shard origins, shared and nested factors. Preserve NVFP4's per-16 E4M3 gain under an F32 gain. Activation input scales belong in the graph. Keep scalar and SIMD conversion consistent. |
| [Coded releases](../../../crates/checkpoint/src/codec/coded.rs) and [trellis](../../../crates/checkpoint/src/codec/trellis.rs) with levels, bitplanes, per-expert rates, rotated bases, inverse Hadamard and mixing, low-rank addition and indirect row tables | Recipes own `Levels`, `Trellis`, `Turned`, `LowRank` and `Rows` reconstruction. Import once, or model an intended runtime operation explicitly in the graph. |
| [Scalar and packed casts](../../../crates/checkpoint/src/codec/cast.rs), chunked widening, scale, bias, broadcast, reduction with retained axes and [unary operations](../../../crates/checkpoint/src/contract.rs#L111) | Keep fixed transformations in import. Cover log of negated values, square root, reciprocal square root, sigmoid, square, reciprocal, floor clamp and exact integer remainder. Validate domains and narrowing. Runtime computation requires an explicit graph operation. |
| [Bicubic resize](../../../crates/checkpoint/src/bicubic.rs) with optional antialiasing, F32 evaluation and half-pixel coordinates | Import recipe owns fixed position tables. Dynamic resize belongs to `tensor-ir`. Resampling changes values even though the old enum calls it a repack. |
| [Transpose and tiled U4](../../../crates/checkpoint/src/recipe.rs), factor permutations, 16 × 64 tiles, padded bands | `tensor` describes the layout. `weights` may physically reorder codes and factors with identical logical coordinates. A mathematical transpose is an import choice or graph operation. Hide padded lanes. |
| [Dispatch](../../../crates/checkpoint/src/codec.rs), inline decoding and [CPU](../../../crates/backend-cpu/src/lib.rs#L269) or [Metal](../../../crates/backend-metal/src/decoded.rs#L116) widening | `compiler` checks the exact signature, layout and target. The device checks the chosen entry at build time. `kernel-lib` or an installed implementation can decode inside the operation. Retire automatic replacement of stored weights with another dtype. Report unsupported combinations. |

**Capability checks to add.** MLX reads cover 2, 3, 4, 5, 6 and 8 bits.
Term construction covers 2, 4, 6 and 8. The reverse map and host encoder
cover 2, 4 and 8. E5M2 has a term without a corresponding host cast.
Compare E8M0 byte `0xff` in [MXFP8](../../../crates/checkpoint/src/codec/mxfp8.rs#L18) and
[block scaling](../../../crates/checkpoint/src/executor/walk.rs#L2769). One path produces NaN and
the other positive infinity. Settle source-specific conventions at import
and test one interpretation per canonical type.

## 3. Compiling a request

The old [contract](../../../crates/checkpoint/src/contract.rs) and
[planner](../../../crates/checkpoint/src/plan.rs) handle both conversion
and device loading. Share planning and validation across `plan` and explicit `plan_conversion`.
Keep the release-specific recipe outside the library.

| Behavior in Pie | Proposed owner and disposition |
| --- | --- |
| `ModelContract`, `TensorContract`, backend callbacks, public and internal outputs, alignment, explicit and inferred shapes, attached scales and offsets | Keep a typed output contract in `weights`. Resolve inferred dimensions before planning. The importer or model definition supplies the keys. Retire backend callbacks and implicit identity for undeclared names. |
| [Inference](../../../crates/checkpoint/src/contract/infer.rs) for `Src`, `Out`, `Fill`, `Const`, `Slice`, `Stride`, `Gather`, `Concat`, `Transmute`, `Shard`, `Experts`, `Repack`, `Cast`, `Scale`, `Bias`, `Unary`, `Sum`, `Coded` | Keep [value expressions](src/algebra.rs), shape checking, references, factors and explicit conversions in `weights`. See the [operator mapping](pact.md). Release-specific reconstruction stays in import recipes. Pie only accepts exact views, assembly and lossless placement. |
| Source and output walks, recursive provenance, identity simplification, direct-plane and read-as-stored queries | Importer retains provenance. `weights` proves a direct borrow from exact source, range, layout, verification and lifetime. A strided read of unchanged values alone cannot prove contiguous access. |
| [Partition](../../../crates/checkpoint/src/contract.rs#L343), rank specialization, replicas and experts | [topology](../topology/src/lib.rs) supplies group facts. `compiler` selects whole, split or replicated heads and expert slots, including wraparound and duplicates. `validator` checks world, rank, divisibility, group origin and coverage. |
| [SliceRecipe](../../../crates/checkpoint/src/slice_recipe.rs) contiguous, strided 2D, segmented and strided-segment reads, per-head or block groups and row-first interleaving | `compiler` decides logical order. The compiler chooses physical padding. `tensor` checks original boxes and group units. `weights` computes checked offsets and copies the requested pieces. Retire TP logic in the network service. |
| [Affine lowering](../../../crates/checkpoint/src/contract/compile.rs), [rectangles](../../../crates/checkpoint/src/extent.rs) and [geometry](../../../crates/checkpoint/src/plan/geometry.rs), split runs, folded strides, permutations, broadcast and computed gathers, zero fill and fragmentation limits | Keep logical geometry in `tensor`. Use bounded physical runs privately in `weights` and import. Check actual strided spans, packed tails, maximum offsets, overflow and excessive fragmentation. Semantic padding requires an explicit request. |
| [Constants](../../../crates/checkpoint/src/plan/constant.rs) and [rewrites](../../../crates/checkpoint/src/contract/rewrite.rs), independent FP8 grids per leg, congruent cuts through scales and homogeneous TP banks | The importer declares scoped constants and source factors. The weight planner guards numerical rewrites. Retire the global synthetic mount. `weights` may combine physical reads if every original identity, factor and destination survives. |
| [Plan builder](../../../crates/checkpoint/src/plan/build.rs), catalog, aliases, duplicate names, missing or repeated FP8 scaling, missing bias and gain, shared views, range encoding, split codes, companion planes and finalization | Importer validates and produces one canonical entry per declared value. `ztensor` validates the stored representation. `weights` verifies delivery of all required fields. A legacy zero-point name may denote an additive bias. |
| Serializable source, buffer, tensor, instruction and schedule tables, [dense IDs](../../../crates/checkpoint/src/plan/index.rs), target masks, statistics and [pass stages](../../../crates/checkpoint/src/plan/pass.rs) | Keep the inspectable [plan](src/plan.rs) and an independently sealed [verified plan](src/validate.rs). Replace backend masks with caller-supplied capabilities. Graph commands remain separate. |
| [Twelve passes](../../../crates/checkpoint/src/plan/passes.rs), [persistent offsets](../../../crates/checkpoint/src/plan/passes/arena.rs), [staging](../../../crates/checkpoint/src/plan/passes/stage.rs), [coalescing and bulk hoisting](../../../crates/checkpoint/src/plan/passes/rewrite.rs), [memory estimates](../../../crates/checkpoint/src/plan/passes/memory.rs) | Keep cross-output ordering, folding, bank coalescing and scratch coloring in `weights`. Report peak simultaneous storage, including workspaces. The caller supplies reservations, existing windows or a bounded sink. |
| [Tile lowering](../../../crates/checkpoint/src/plan/passes/tile.rs), named CUDA cast and row scaling, [target checks](../../../crates/checkpoint/src/plan/passes/validate.rs) | The weight environment lists authorized transforms. The verified batch selects the implementation. The caller submits it unchanged. Pie supplies encoding-preserving operations only. Its graph compiler separately chooses compute kernels. |
| [Independent verification](../../../crates/checkpoint/src/verify.rs) exposes views, demands, violations and a count certificate. Checks schedule permutation, fill order, unique public finalization, hidden private buffers, view coverage, nonoverlap, alignment, files, factors and optional contract agreement | Keep an independent structural validator in `weights`. Source adapters admit headers and verify bytes. The graph validator checks logical pieces and the model loader checks model agreement. |

**Checks that need strengthening.** [Verification](../../../crates/checkpoint/src/verify.rs#L340)
can skip an invalid final view and approximates some strided writes
by dense byte counts. Its contract comparison covers only part of the
quantized type. Reject out-of-bounds windows, cycles and invalid depth
explicitly. Compare the complete canonical type. Check every destination
element against an independent coordinate enumeration for small shapes.
Calling [compile](../../../crates/poem-compiler/src/identify.rs#L722) does not itself
establish that the separate [verification step](../../../tools/ztensor/src/import.rs#L1484) ran.

## 4. Reading, writing and executing

| Behavior in Pie | Proposed owner and disposition |
| --- | --- |
| [Writer](../../../crates/checkpoint/src/file/write.rs) creates generic and serving artifacts, groups, aliases, ordering, text metadata, typed and profiled entries, per-row blocks, buffered and incremental tensors | Importer chooses grouping and profiles. [ztensor::Writer](../ztensor/src/write.rs) owns wire types, lengths, alignment, plane ordering, digests, version rules and final publication. Keep the old 1 MiB and 4 KiB defaults local to their format and writer. |
| [Emitter](../../../crates/checkpoint/src/file/emit.rs) assembles leaf and multipart objects, streams chunks, checks tiling, space margin and lengths, syncs temporary output and renames | `ztensor` checks the complete publication before commit. The application supplies output handles, disk budget, free-space check and platform-specific atomic publication. Preserve the old generation on interruption. |
| [Artifact](../../../crates/checkpoint/src/file/serve.rs#L143), header-only reads, sequence, spans, alignment, tiling faults, direct location, mapped and copied reads, memory mounts and chunk seams | [Source and Resolver](../ztensor/src/read.rs) pin a generation and resolve validated shard IDs. Support file, mapped, chunked, asynchronous browser and lazy remote reads. Retain a borrow only with stable contiguous verified coverage. Distinguish location from permission to use bytes. |
| Full, per-object, block and read-set verification, digest algorithms, table pages, merged read runs and checked byte counts | [ztensor](../ztensor/src/access.rs) owns decoded coverage, table integrity and precise faults. `weights` requests all intersecting blocks or the whole object if necessary. Do not skip a partial block or trust missing evidence. |
| [FirstReads](../../../crates/checkpoint/src/file/serve.rs#L498), row pieces, missed pages, [parallel lanes](../../../crates/checkpoint/src/file/lanes.rs), background checks overlapping a copy, deferred SSD reads | Keep verified ranges scoped to an immutable generation in `ztensor`. `weights` schedules bounded reads. `shard` delays consumption until verification and upload complete, including first use after eviction. Concurrent checks must agree on a failure. |
| [Execution](../../../crates/checkpoint/src/executor.rs), owned host arena, caller [backing](../../../crates/checkpoint/src/executor/arena.rs), [sink](../../../crates/checkpoint/src/executor/sink.rs), streaming, progress, read-rate learning, parallel reads and cache statistics | Importer owns conversion progress and output streams. `weights` owns bounded reads and verified writes to a caller destination. The [shard](../shard/src/storage/weights_io.rs) supplies staging leases and starts each command batch. Keep telemetry per instance. Count an actual borrow separately from a copied extent. |
| [Walk](../../../crates/checkpoint/src/executor/walk.rs#L203) allocates, fills, writes direct and bulk extents, gathers, runs tile maps, creates nested views and finalizes. Tracks uses, releases temporaries and poisons debug storage | `weights` follows the verified schedule. Each submitter retains the actual storage through completion. The caller publishes finished outputs and isolates torn copies. |
| Tile maps for decode, encode, transcode, reblock, repack, scale, bias, unary, gather, sum, split, coded and cast, with optional named-kernel hooks | Standalone callers may request explicit conversions. In Pie only import can request them. Reject unsupported transforms before execution. |
| [Walk digests](../../../crates/checkpoint/src/executor/digests.rs#L71), duplicate spans, in-order hashing after parallel reads and final checks | Retire best-effort serving verification. The legacy walk can skip unavailable tables, unsupported spans and partial blocks. A final check can fail after a sink has observed earlier writes. Keep the whole destination private on all paths, including cancellation. |
| [SourceLedger and release](../../../crates/checkpoint/src/consume.rs), physical read ranges, repeat and side reads, overlaps, canonical paths, sparse file reclamation on Linux, macOS and Windows | Keep destructive reclamation exclusively in the explicitly authorized [import tool](../../../tools/ztensor/src/import.rs#L1600). Require proven exclusive ownership and last use across aliases, metadata and pending reads. Preserve length and neighbours. Skip unsafe or unsupported release. A serving handle never modifies its source. |
| [Errors](../../../crates/checkpoint/src/error.rs), contract, shard, checkpoint, unsupported, overflow and internal failures | Each owner preserves typed causes and checked arithmetic. Include affected name, range or rank where relevant. Keep operator advice at the application boundary. A corrupt file, unknown type and unsupported device operation require different remedies. |

## 5. Caches, network and version changes

| Behavior in Pie | Proposed owner and disposition |
| --- | --- |
| [BlobStore](../../../crates/checkpoint/src/blobs.rs) caches transformed planes by recipe and content, checks payloads, rebuilds corrupt entries, renames temporary files and evicts by approximate modification time | `weights` owns equivalence and revalidation of a repack. Include content, original box, factors, exact type, layout and recipe revision. The application supplies isolated storage and budget. Keep disposable copies independent of source availability and device residency. |
| [BlobCache](../../../crates/checkpoint/src/slice_recipe.rs#L354) stores projected rank files. [Client](../../../crates/checkpoint/src/stream.rs#L658) compares a request index and manifest, verifies retained files, rebuilds a minimal artifact and publishes by synced rename | Keep optional persistent caching behind the supplied source. Use `ztensor` for publication and verification. A partial, stale or corrupt cache entry is unusable. The two old caches disagree on zero budget, one unlimited and one rejecting nonempty entries. Express disabled and unlimited explicitly. |
| [Head server](../../../crates/server/src/backend.rs#L943) and [native TCP service](../../../crates/checkpoint/src/stream.rs#L276), endpoint reuse, framing, optional token, timeouts, size limits, bounded clients, errors and shutdown | `server` manages peer sessions and routing. `bin/` connects an authorized transport to a generation-pinned `ztensor::Source`. Preserve bounds and failure reporting. Keep `cluster` on service discovery and `comm` on rank exchanges. Neither needs to parse weight files. |
| Rank requests, object and companion resolution, metadata, local shape, sorted names, deduplication, incremental checksums and cache hits | Prefer verified range reads from a pinned root. Current code materializes data before the hit decision, deduplicates by name and projects only some leaf representations. Cache by complete request. Never collapse different cuts of one name. Preserve repeated destinations while sharing identical reads. |
| [Shard fallback](../../../crates/shard/src/core.rs#L1450), [XLA defaults](../../../crates/backend-xla/src/weights.rs#L301) and automatic cache opening | Retire `PIE_FORCE_WEIGHT_STREAM`, implicit home and temporary directories in libraries. The application supplies source choice, storage capability and quota. `shard::storage` decides device residency and eviction under its assigned budget. |
| [Overwrite](../../../crates/checkpoint/src/overwrite.rs), held and absent slots, exact name coverage, direct sources and concatenations, widest-plane scratch, planned arena or streaming fallback, one callback per slot | Standalone clients retain refit. In serving, `weights` delivers only values from the fixed snapshot. `shard` checks destination geometry, version, layout and completion. Preserve efficient direct copies only when verified. See [CUDA](../../../crates/backend-cuda/src/weights.rs#L1711) and [Metal](../../../crates/backend-metal/src/weights.rs#L505). |
| Partial replacement, multi-rank readiness, in-flight readers and cached state | Start a separate worker for a different binding. [ShardGroup](../shard/src/group.rs) checks all ranks before publishing the registration. Drain the old worker before reclaiming its storage. Reject incompatible state reuse separately from plan reuse. Quarantine damaged copies. |

Two concrete failure paths deserve tests before optimizing the reader.

* [Remote preparation](../../../crates/checkpoint/src/stream.rs#L345) can read bytes and mint new
  checksums without first checking the original payload. A transfer
  checksum covers the transmitted bytes. Verify them against the pinned
  source's integrity information as well. A peer cannot establish its own
  authority by sending a matching digest.
* [Held](../../../crates/checkpoint/src/overwrite.rs#L15) lacks dtype. Its [shape predicate](../../../crates/checkpoint/src/overwrite.rs#L96)
  accepts different ranks for dense tensors and bypasses dimensions for
  other encodings. Equal byte length admits F16 versus BF16. Require exact
  graph and physical destination checks before any write. If both copies
  cannot fit, refuse or drain users before destructive reuse. Once an old
  copy is overwritten, continued availability requires a verified restore.

## 6. Evidence and next checks

### Reproduced cases

Three temporary probes used local synthetic files and the public API
at `afa2f16`. They describe the behavior of these entry points. A caller
may perform additional checks before a model reaches a device.

| Probe | Observed result | Consequence |
| --- | --- | --- |
| Start with the [overwrite fixture](../../../crates/checkpoint/tests/checkpoint/a_checkpoint_written_over_held_planes_lands_where_they_lie.rs). Flip the low bit of the first F32 in `a` after writing. Fetch the first row over loopback with TP world 2, rank 0, axis 0 and segment length 2. | [Source verification](../../../crates/checkpoint/src/file/zt.rs#L167) reported a digest mismatch. [Fetch](../../../crates/checkpoint/src/stream.rs#L683) succeeded. Verification of the new file returned `Ok(1)`. Its row matched the corrupted bytes exactly. | Check the source before minting an independently trusted cache entry. Cover corruption outside the requested row in the same verification block too. |
| Keep the fixture's `w.a` declaration at `[2, 3]` and vary the 24-byte held slot. | Both `Overwrite::plan` and `Overwrite::streaming` accepted `[2, 3]`, rejected `[3, 2]` and accepted `[6]`. | Check the complete logical type separately from any explicit flattening used for storage. |
| Write two single-object files named differently. Both contain `a` with the six F32 values 1 through 6, one shaped `[2, 3]` and one `[6]`. | [artifact_identity](../../../crates/checkpoint/src/file/zt.rs#L182) returned identical bytes. It includes names and digests but omits declared dimensions. | The digest alone cannot prove model or cached-state compatibility. Check the effective graph and typed bindings as well. |

### Scope

The [manifest](../../../crates/checkpoint/Cargo.toml), [public modules](../../../crates/checkpoint/src/lib.rs), all 65 source
files and the [integration suite](../../../crates/checkpoint/tests/checkpoint/main.rs), including its [release fixture](../../../crates/checkpoint/tests/checkpoint/release.rs), were reviewed. Cargo metadata
lists 18 other packages declaring a normal dependency, including conditional
ones. Only `ztensor-cli` requests `import` as a normal dependency.
The self dev-dependency enables it in tests. Check a minimal library build
separately. `testkit` supplies [synthetic artifacts](../../../crates/checkpoint/src/testkit/artifact.rs)
and [dense provenance replay](../../../crates/checkpoint/src/testkit/reference.rs). Keep these
[test helpers](../../../crates/checkpoint/src/testkit.rs) out of production. The graph evaluator in
`reference` should remain independent of file layouts.

The native library built separately with no default features and with
`import`. The all-features run passed 32 unit and 48 integration tests.
No GPU, browser, multi-host deployment or full model release was exercised.
The three probes above are observations outside the permanent test suite.

| Caller family | Existing use and proposed handoff |
| --- | --- |
| `pie-poem`, `pie-poem-compiler`, `pie-artifact`, `ztensor-cli` | [Release rules](../../../crates/poem/src/star/formats.rs), [identification](../../../crates/poem-compiler/src/identify.rs), [catalog](../../../crates/artifact/src/catalog.rs), [adapter casting](../../../crates/artifact/src/adapters.rs#L565) and [conversion](../../../tools/ztensor/src/import.rs) move to independent import recipes, checked startup binding and wire I/O. Retire per-call adapter casting. |
| `server`, `runtime`, `engine`, `shard` | [Runtime discovery](../../../crates/runtime/src/engine/load.rs) and [contract passing](../../../crates/engine/src/load.rs#L317) move to application composition and model opening. Pass pinned readers to shards. Runtime sees logical versions. |
| `backend-cpu`, `backend-cuda`, `backend-metal`, `backend-gpu`, `backend-wgpu`, `backend-vulkan`, `backend-xla`, `backend-cerebras`, `pie-wafer`, `tune` | Replace storage-specific dependencies with declared target support, [whole-program constraints](../program/src/lib.rs), checked bindings and device work. Keep [deferred reads](../../../crates/backend-cuda/src/checkpoint_serving.rs) and [transpose](../../../crates/backend-xla/src/weights.rs#L908) covered. A manifest edge alone does not establish a live call. |

The final column below is pending work for the proposed owners. Existing
tests exercise legacy behavior, including several cases under one test name.

| Existing evidence | Acceptance case for the new owner |
| --- | --- |
| [Duplicate release](../../../crates/checkpoint/tests/checkpoint/a_release_shipping_its_weights_twice_reads_the_whole_file.rs), [GGUF parts](../../../crates/checkpoint/tests/checkpoint/a_split_gguf_reads_as_the_whole_from_any_of_its_parts.rs), [Torch names](../../../crates/checkpoint/tests/checkpoint/a_torch_voice_beside_a_release_reads_as_its_own.rs), [Diffusers](../../../crates/checkpoint/tests/checkpoint/a_diffusers_pipeline_reads_as_one_prefixed_name_space.rs) | Import the same selected files in different directory orders. Compare exposed entries, reject missing required parts, preserve named sidecars and report conflicting roots. Exercise each optional reader with a real fixture. |
| [GGUF split](../../../crates/checkpoint/tests/checkpoint/a_gguf_q4_0_or_q8_0_block_lands_split_and_bit_exact.rs), [K blocks](../../../crates/checkpoint/tests/checkpoint/a_k_quant_block_holds_what_its_description_says.rs), [group codes](../../../crates/checkpoint/tests/checkpoint/a_grouped_code_is_chosen_against_its_stored_scale.rs), [coded releases](../../../crates/checkpoint/tests/checkpoint/a_release_s_own_codes_read_out_as_values.rs), [conversion](../../../crates/checkpoint/tests/checkpoint/ztensor_convert.rs) | Compare imported codes and factors against independent vectors. Check rounding, special values and typed rejection. Preserve bit-exact cases separately from explicitly rounded conversions. |
| [FP8 attachments](../../../crates/checkpoint/tests/checkpoint/fp8_codes_are_read_out_only_under_their_factors.rs), [exponents](../../../crates/checkpoint/tests/checkpoint/an_fp8_plane_beside_e8m0_exponents_reads_under_them.rs), [pre-sharded grids](../../../crates/checkpoint/tests/checkpoint/a_pre_sharded_fp8_weight_reads_each_chunk_under_its_own_factors.rs) | Split through a group, repeat a source with independent origins and read only one rank. Compare every value and factor with a full decode. Refuse missing or double scaling. |
| [Constants](../../../crates/checkpoint/tests/checkpoint/a_constant_lands_as_the_bytes_it_carries.rs), [integer remainder](../../../crates/checkpoint/tests/checkpoint/a_remainder_folds_ids_exactly.rs), [sum](../../../crates/checkpoint/tests/checkpoint/a_sum_keeps_its_axes_and_scales_through_them.rs), [range encoding](../../../crates/checkpoint/tests/checkpoint/an_encode_by_ranges_lands_what_a_whole_one_lands.rs), [bank widening](../../../crates/checkpoint/tests/checkpoint/a_widened_bank_holds_one_tensor_at_a_time.rs) | Check full versus bounded import, unsigned extremes, reduction axes and peak scratch. Serving must never silently repeat numerical preprocessing. |
| [Broadcast](../../../crates/checkpoint/tests/checkpoint/a_broadcast_gather_lands_as_one_gather_write.rs), [computed gather](../../../crates/checkpoint/tests/checkpoint/a_computed_buffer_permuted_lands_as_one_gather.rs), [views](../../../crates/checkpoint/tests/checkpoint/a_view_of_a_view_windows_the_buffer_beneath.rs), [interleave](../../../crates/checkpoint/tests/checkpoint/two_computed_halves_interleave_a_block_at_a_time.rs), [replicas](../../../crates/checkpoint/tests/checkpoint/a_replicated_shard_lands_on_every_rank_of_its_group.rs), [planner](../../../crates/checkpoint/tests/checkpoint/storage_compiler.rs) | Check the QKV example above, repeated EP slots, zero tails, overlapping destinations and physical stride gaps. Compare tiled bytes and factor origins. Validate observable results independently of instruction count. |
| [Serving files](../../../crates/checkpoint/tests/checkpoint/serving_artifact.rs), [memory mounts](../../../crates/checkpoint/tests/checkpoint/memory_mount.rs), [stream tests](../../../crates/checkpoint/src/stream.rs#L935), [blob tests](../../../crates/checkpoint/src/blobs.rs#L301) | Compare local, lazy, mapped, remote and cached slices. Corrupt an adjacent byte in a covering block, the table, an asset and the original before transfer. Change generation mid-read. Cancel after one successful write. No bad copy becomes visible. |
| [Held slots](../../../crates/checkpoint/tests/checkpoint/a_checkpoint_written_over_held_planes_lands_where_they_lie.rs) | Reject equal-byte dtype, rank and factor mismatches before writing. Fail the last rank after others finish, delay an old-version read and repeat a completion. Never mix generations or reuse stale state. |

### Remaining integration work

Follow the [standalone checks](pact.md) and [delivery checks](README.md#delivery-acceptance-cases).
Test rank projection and slot assembly separately from physical scheduling. Keep conversion
fixtures in import tests and exercise the same checked execution path for
a full load, a missing bank and a trainer refit.
