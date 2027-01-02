# Hardware facts in current Pie

This is a source audit of [Pie at afa2f16b9d](https://github.com/pie-project/pie/tree/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c). The links in this file pin
the observations to that revision. See the [contract and acceptance cases](README.md)
for the proposed behavior and the checks that still need real devices.

## Why split the old records?

- [Capabilities](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/engine/src/caps.rs#L101) mixes model inputs, costs and room for the next batch.
  Switching models should leave the instruction set alone.
- [DeviceProfile](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/poem-compiler/src/budget.rs#L279) includes a binding overlap rule [supplied by the GPU path](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/backend-gpu/src/serve.rs#L2492)
  and [used during planning](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/poem-compiler/src/temporal.rs#L141). Preserve that rule even if all timing data is deleted.
- [Platform](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/poem-ir/src/trace.rs#L53) checks dtype, placement and operations. Even [weight rank](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/poem-ir/src/trace.rs#L67)
  changes eligibility. Check the particular implementation against the graph.
  Preserve the canonical encoding unless the graph explicitly converts it.
- [DevSnapshot](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/poem/src/star/pattern.rs#L400) combines peer access, measurements and CUDA limits.
  The [GPU path](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/backend-gpu/src/plugins.rs#L471) inherits defaults and [Metal](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/backend-metal/src/plugins.rs#L92) supplies a fixed SM count.
  Project only verified facts to an external cover. A proposal grants no rights.
- Keep [profile assumptions](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/profile/src/profile.rs#L521) as lookup conditions. Enforce mandatory
  [selection rules](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/poem-compiler/src/fuse/select.rs#L670) independently. A [preflight probe](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/tools/pie-doctor/src/doctor.rs#L584) is diagnostic.
- Retire the [universal SM count check](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/poem-compiler/src/lib.rs#L172). [CPU](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/backend-cpu/src/lib.rs#L1774), [XLA](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/backend-xla/src/api.rs#L692) and [Cerebras](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/backend-cerebras/src/backend/mod.rs#L154)
  should never have to pretend they have one SM.
- Replace the [global guest library intersection](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/runtime/src/pipeline/program.rs#L14) at [bootstrap](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/runtime/src/bootstrap.rs#L437) with
  per-rank candidates. Intersect only for participants that need shared code.

## Checks across boundaries

The field inventory below covers the original structures. Several
requirements become visible only at the point of use.

- [CUDA build selection](../../../crates/backend-cuda/src/kernels_cuda/jit/root.rs#L175)
  needs a selected build mode and toolkit check in addition to the
  supported modes. Check opt-in, cluster and occupancy on the function.
- [Vulkan device setup](../../../crates/backend-vulkan/src/device/ctx.rs#L301)
  enables shader int64 separately. Keep buffer size, allocation size and
  binding range distinct. Apply [driver exclusions](../../../crates/backend-vulkan/src/device/ctx.rs#L1697)
  before a risky pipeline build.
- [Metal routing](../../../crates/backend-metal/src/kernels_metal/linear/moe.rs#L2182)
  needs a control read, a group bound and a check after production.
  [Launch cases](../device/tests/launch.rs) distinguish a fixed wave,
  a lower bound and verified lane order.
- The [XLA configuration](../xla/src/lib.rs) selects an ordinal and
  checks pinned parameters and unknown costs. [Wafer configuration](../cerebras/src/lib.rs)
  carries authorized gross geometry. [Placement](../compiler-cerebras/src/lib.rs)
  reserves margins once and the final link must fit.

## Execution paths

| Path | Evidence and resulting boundary |
|---|---|
| CUDA | Scope the [architecture cache](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/backend-cuda/src/kernels_cuda/jit/cache.rs#L703) to the opened context. Check [SM variant and NVRTC](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/backend-cuda/src/kernels_cuda/jit/root.rs#L229) separately and verify [function occupancy](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/backend-cuda/src/kernels_cuda/jit/kernel.rs#L301) after build. |
| ROCm | gfx90a can [read E4M3 KV](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/backend-cuda/src/kernels_rocm/attn/kv.rs#L30) and still reject [FP8 multiplication](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/backend-cuda/src/kernels_rocm/linear/act_quant.rs#L587). Preserve encoding and wave mode. Check [hipBLASLt](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/backend-cuda/src/kernels_rocm/hip/lt_grouped.rs#L183) availability and version independently. |
| Metal | The [Apple10 QMM layout](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/backend-metal/src/kernels_metal/tuning.rs#L99) is a correctness condition. The [thread limit](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/backend-metal/src/program/compile.rs#L177) comes from the pipeline. Register [ANE](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/backend-metal/src/kernels_metal/ane/mod.rs#L40) only with working, authorized service access. |
| Vulkan | Separate [storage and arithmetic](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/backend-vulkan/src/device/ctx.rs#L1592). A default width may exceed the guaranteed minimum. Keep complete [cooperative matrix tuples](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/backend-vulkan/src/device/ctx.rs#L1642). Scope [numerical exclusions](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/backend-vulkan/src/device/ctx.rs#L2107) to the implementation tested. Never loosen graph tolerances. |
| WebGPU | Use [enabled features](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/backend-wgpu/src/device/ctx.rs#L835) from the [adapter offer](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/backend-wgpu/src/device/ctx.rs#L697). The [XOR shuffle test](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/backend-wgpu/src/device/shuffles.rs#L9) covers specific workgroup shapes. Check [allocation and binding sizes](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/backend-wgpu/src/device/memory.rs#L249) separately. |
| CPU | Query the [inference CPU](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/backend-cpu/src/lib.rs#L222) for execution. [Host AVX2 decoding](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/checkpoint/src/codec/mxfp4.rs#L32) belongs to the host codec even when producing GPU weights. |
| XLA | Check the [PJRT platform](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/backend-xla/src/pjrt/mod.rs#L546). Retire [guessed V6e geometry](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/backend-xla/src/chip.rs#L45) as proof. Distinguish [local memory and HBM](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/backend-xla/src/serve.rs#L834) from [final executable costs](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/backend-xla/src/pjrt/mod.rs#L933). |
| Cerebras | Verify [fabric generation](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/backend-cerebras/src/kernels_cerebras/compile/toolchain.rs#L23) and [PE limits](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/backend-cerebras/src/kernels_cerebras/compile/check.rs#L22). Code-size regressions are estimates. A [host guest path](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/backend-cerebras/src/guest.rs#L1) says nothing about wafer operations. |

## Checks that involve other owners

- Separate [physical accounting](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/engine/src/load/host_tier.rs#L1), [pointer reachability](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/engine/src/transfer.rs#L19) and [mapped files](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/backend-cuda/src/serve/load/room.rs#L92).
  Check synchronization and retain each allocation through its last reader.
  [ROCm allocation](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/backend-cuda/src/device/elastic.rs#L16), [Metal sparse buffers](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/backend-metal/src/device/sparse.rs#L1), [Vulkan descriptors](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/backend-vulkan/src/device/ctx.rs#L1723)
  and [WebGPU queue handling](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/backend-wgpu/src/device/gpu.rs#L9) remain device mechanisms.
- Split [StorageTarget](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/checkpoint/src/plan.rs#L86) after rank projection. Pass the standalone library
  the permitted operations, constraints and budget through its own environment.
- Combine [implementation capture restrictions](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/poem-ir/src/cover.rs#L172) with the [actual peer path](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/backend-cuda/src/comm.rs#L264)
  and live bindings. A failed recording still permits a legal direct execution.
- [Node advertisements](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/server/src/rendezvous.rs#L387) guide [placement](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/server/src/topology.rs#L491). Require [working channels](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/comm/src/lib.rs#L225)
  and reservations before starting. Preserve [rank agreement](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/shard/src/group.rs#L2271) on messages,
  order, layouts, numerical contracts and any shared code. Different local
  catalogs are safe only when those obligations can be proved.
- Move [device selection](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/server/src/backend.rs#L148), [ROCm settings](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/backend-cuda/src/kernels_rocm/hip/sys.rs#L381) and [PJRT paths](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/backend-xla/src/pjrt/mod.rs#L300) to the
  entry point. Each device checks whether the requested configuration works.
- Test [Cerebras stream](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/backend-cerebras/src/prepare.rs#L492) and [unit](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/backend-cerebras/src/prepare.rs#L691), [CUDA](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/backend-cuda/src/kernels_cuda/jit/root.rs#L198) and [PJRT](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/backend-xla/src/device.rs#L762) cache
  reuse across code revisions, settings, hardware generations and toolchains.
  Cache separation is a test requirement here, not an observed failure.

## Field inventory

The 318 declarations below come from 38 structs. Repeated concepts count once per declaration. Arrows mark data flow. The middle column names the destination, including the owner of any replacement for a retired field.

### [engine · DeviceFacts](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/engine/src/caps.rs#L8)

| Existing fields | Owner | Decision |
|---|---|---|
| `backend` | target | Select the execution path. Keep product names and identities on the device. |
| `domain` | device | Map real devices to memory domains. |
| `sms` | target / profile | Retain verified unit counts where relevant. Estimates only rank candidates. |
| `unified_memory` | device | Account once for shared physical memory. Test direct access and coherence separately. |
| `fp8_native`, `native_mxfp4_moe` | target + compiler | Retire both flags. Match the instruction variant and the operation independently. |
| `storage_alignment`, `storage_max_tile_bytes` | target → shard → weights | Pass hard constraints through the caller. The planner selects tiles within the shard budget. |
| `codegen_backend`, `library_forms` | kernel-codegen + device | Check emitters and installed implementations per rank. Retire the process-wide intersection. |

### [poem · DevSnapshot](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/poem/src/star/pattern.rs#L400)

| Existing fields | Owner | Decision |
|---|---|---|
| `target`, `sm_major`, `sm_minor`, `max_smem`, `max_smem_optin`, `max_storage_buffers` | target | Expose only relevant ISA and limit facts to cover configuration. |
| `sm_count` | target / profile | Use verified unit counts as facts and estimated counts for cost only. |
| `tcgen05`, `warp_block_scale` | target + kernel-codegen + device | Check exact instruction mode, emitter support and actual RTC build separately. |
| `max_cluster` | device → target | Publish only a verified bound. Recheck the compiled function. |
| `ipc_p2p` | comm | Verify the actual peer pair, direction and channel. |
| `launch_ns`, `cached_gbps`, `rows_vec` | profile → compiler | Time, bandwidth and row preferences cannot change numerical semantics. |

### [backend-cuda · DeviceMeta](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/backend-cuda/src/plugins.rs#L41)

| Existing fields | Owner | Decision |
|---|---|---|
| `ordinal` | device | Select a context locally. |
| `sm_count`, `sm_arch`, `sm_major`, `sm_minor`, `max_smem`, `max_smem_optin` | target | Use the opened device’s ISA and distinct default and opt-in limits. |
| `tcgen05`, `warp_block_scale`, `max_cluster` | target + device | Separate ISA and cluster limits from toolkit and function acceptance. |
| `launch_ns`, `cached_gbps`, `rows_vec` | profile | Use only for ranking. |

### [backend-vulkan · Device](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/backend-vulkan/src/chip.rs#L59)

| Existing fields | Owner | Decision |
|---|---|---|
| `name`, `vendor`, `cores` | device + profile | Identify the device and estimate cost. Product names cannot authorize operations. |
| `discrete` | device | Account for physical memory. |
| `subgroup`, `coopmat`, `coopmat_bf16` | target + vulkan | Keep exact widths, operations and matrix tuples. Apply driver exclusions separately. |

### [backend-wgpu · Device](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/backend-wgpu/src/chip.rs#L54)

| Existing fields | Owner | Decision |
|---|---|---|
| `name`, `vendor`, `cores` | device + profile | Identify the device and estimate cost. Product names cannot authorize operations. |
| `subgroup_min`, `f16` | target + wgpu | Use enabled shader features. A lower bound on width cannot establish lane order. |

### [backend-xla · Tpu](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/backend-xla/src/chip.rs#L20)

| Existing fields | Owner | Decision |
|---|---|---|
| `generation`, `vmem_mib`, `mxu` | target + compiler-xla | Require known geometry when a lowering relies on it. Estimates guide tuning only. |
| `hbm_gib` | device | Distinguish physical total, free space and policy budget. |

### [poem-ir · Unread](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/poem-ir/src/trace.rs#L20)

| Existing fields | Owner | Decision |
|---|---|---|
| `dense`, `dtype`, `step` | compiler registry | Check operation, representation and shape together. Retire implicit conversion. |

### [profile · Target](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/profile/src/registry.rs#L98)

| Existing fields | Owner | Decision |
|---|---|---|
| `assumes`, `device`, `name_contains`, `tier` | profile | Match measurement metadata only. |

### [poem-compiler · DeviceProfile](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/poem-compiler/src/budget.rs#L279)

| Existing fields | Owner | Decision |
|---|---|---|
| `sms` | target / profile | Separate actual unit counts from throughput estimates. |
| `empty_launch_us`, `cond_fixed_us`, `cond_per_arm_us`, `fat_region_us`, `fork_floor_us`, `family_us` | profile → compiler | Rank candidates by measured costs. |
| `side_streams`, `branches`, `dag_streams`, `dag_streams_until`, `synth_regions`, `synth_anchors`, `exclusive`, `grouped` | compiler | Select legal concurrency and fusion using dependencies and costs. The device creates queues. |
| `overlap` | target + compiler + device | Enforce storage overlap restrictions even without measurements. Check actual ranges again. |
| `chunk` | ChunkProfile | Split this aggregate by the individual constraints below. |

### [poem-compiler · FamilyCosts](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/poem-compiler/src/budget.rs#L328)

| Existing fields | Owner | Decision |
|---|---|---|
| `attn`, `collective`, `conv`, `custom`, `elemwise`, `gather`, `linear`, `sampling`, `ssm` | profile → compiler | Estimate cost by operation family. |

### [poem-compiler · ChunkProfile](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/poem-compiler/src/chunk/profile.rs#L10)

| Existing fields | Owner | Decision |
|---|---|---|
| `target_chunk_bytes`, `least_chunk_bytes`, `segment_bytes` | shard | Choose allocation and reservation policy within device bounds. |
| `segment_grain` | device | Retain mapping granularity. Expose only alignment a program relies on. |
| `max_binding_bytes`, `row_align`, `tile_bytes` | target + program | Separate binding ceilings from the alignment and tile chosen by an implementation. |
| `concurrency`, `context` | bin + runtime | Supply expected load explicitly. The runtime selects requests. |
| `cut_experts`, `layer_floor`, `tma_rows` | compiler | Derive from access patterns, simultaneous use and partitioning. |
| `state_f32`, `rs_corrected`, `rs_scalars`, `token_slot`, `full_from` | state + compiler | Describe state formats and storage needed by the program. |

### [checkpoint · StorageTarget](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/checkpoint/src/plan.rs#L86)

| Existing fields | Owner | Decision |
|---|---|---|
| `backend`, `tile_map_mask` | shard → weights | Accept only allowed commands and trusted transformation contracts through Environment. |
| `tp_rank`, `tp_size`, `ep_rank` | topology → compiler | Project once. Give weights the resulting values and destinations. |
| `max_tile_bytes`, `preferred_alignment` | weights | Keep a hard ceiling separate from a preferred alignment. |

### [checkpoint · TileMapFacts](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/checkpoint/src/plan/passes/tile.rs#L50)

| Existing fields | Owner | Decision |
|---|---|---|
| `blocked_scale`, `compact_source`, `dest_dtype`, `has_source`, `in_place`, `kind`, `max_tile_bytes`, `operands_in_arena`, `shape`, `source_dtype`, `transform_from`, `transform_to` | weights | Check source and destination encodings, in-place legality and temporary space per load. |

### [engine · Capabilities](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/engine/src/caps.rs#L101)

| Existing fields | Owner | Decision |
|---|---|---|
| `device`, `pools`, `chunks`, `limits`, `guest_cost` | Component owners | Retire the aggregate. See the component rows below. |
| `facts`, `inputs`, `classes` | tensor-ir → compiler | Keep model semantics distinct from active paths in a particular call. |
| `ports`, `geometry`, `picture_row_cuts`, `picture_ceilings`, `bidirectional_attention`, `has_attn_page_mask` | compiler + device → shard → batch | Intersect graph ports with paths the chosen implementation actually supports. |
| `media_encode` | media + compiler | Separate host codecs from model operations. |
| `rs_verbs`, `windowed_state`, `rs_snapshots`, `pages_per_lane` | state + device | Check formats, writes, sharing and implementation limits. |
| `hold_for_arrivals` | runtime | Decide whether to wait for requests. |
| `frames_in_flight`, `ring_cells` | shard + device | Report reservations and available queue capacity. |
| `mixed_lanes`, `steps` | compiler + device → shard → batch → runtime | Publish admissible combinations. A missing recording never forbids an otherwise legal call. |
| `host_ops` | inferlet + compiler | Separate workload choice from implementation selection. |

### [engine · HostOps](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/engine/src/caps.rs#L245)

| Existing fields | Owner | Decision |
|---|---|---|
| `beam_list` | inferlet | Remove beam search from engine capabilities. The caller supplies the algorithm. |

### [engine · MixedRung](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/engine/src/caps.rs#L299)

| Existing fields | Owner | Decision |
|---|---|---|
| `decode_lanes`, `prompt_lanes` | batch | Express simultaneous input bounds for the selected program. |

### [engine · PoolFacts](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/engine/src/caps.rs#L96)

| Existing fields | Owner | Decision |
|---|---|---|
| `adapter_banks`, `adapter_attachments`, `has_lora`, `lora`, `adapters` | retired | A call cannot choose weights. Bind any static correction at startup. |

### [engine · FireLimits](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/engine/src/caps.rs#L28)

| Existing fields | Owner | Decision |
|---|---|---|
| `max_lanes`, `max_tokens`, `max_page_refs`, `max_context`, `prefill_lanes`, `max_readouts`, `max_plane_readouts`, `replayed_rows`, `max_images`, `max_patch_rows`, `max_clips`, `mask_bits` | compiler + device → shard → batch | Publish hard input limits. The shard still reserves current capacity. |
| `prefill_rows`, `beside_rows`, `dispatch_depth` | runtime | Keep preferred sizes and submission policy separate from hard program bounds. |

### [engine · GuestCost](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/engine/src/caps.rs#L342)

| Existing fields | Owner | Decision |
|---|---|---|
| `submit_bound_ns` | target + compiler + device | Require safe dispatch bounds and submission splits independently of timing data. |
| `launch_ns`, `elementwise_gbps` | profile → compiler | Estimate elapsed time. |
| `sizes_stages` | compiler + shard | Derive simultaneously live stages and reserve their space. |

### [eta-ir · EngineCaps](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/eta-ir/src/registry.rs#L170)

| Existing fields | Owner | Decision |
|---|---|---|
| `attn_page_mask` | compiler + device → shard → batch | Expose supported ports of the selected graph and program. |

### [engine · StepFacts](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/engine/src/shapes.rs#L535)

| Existing fields | Owner | Decision |
|---|---|---|
| `attachments`, `buffers`, `max_lanes`, `max_readouts`, `max_tokens`, `mixed`, `rungs` | compiler + device → shard → batch | Keep only program input and execution constraints. |

### [engine · StepRules](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/engine/src/shapes.rs#L33)

| Existing fields | Owner | Decision |
|---|---|---|
| `kinds`, `treatments` | runtime + batch | Check call composition against admitted combinations. |
| `draft_depth`, `period_us` | inferlet + runtime | Separate algorithm depth from service cadence. |

### [engine · ProgramFacts](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/engine/src/program.rs#L222)

| Existing fields | Owner | Decision |
|---|---|---|
| `adapter`, `adapter_channels`, `instance`, `rings` | device + state | Declare program channels and state contracts. |

### [engine · ReadoutFacts](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/engine/src/program.rs#L272)

| Existing fields | Owner | Decision |
|---|---|---|
| `landing`, `store_rows` | compiler + shard | Plan output layout and reserve space. |

### [engine · RingFacts](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/engine/src/program.rs#L330)

| Existing fields | Owner | Decision |
|---|---|---|
| `capacity`, `cell_bytes`, `channel`, `footprint` | device + shard | Separate cell geometry from reserved capacity. |

### [engine · ChunkFacts](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/engine/src/chunk.rs#L88)

| Existing fields | Owner | Decision |
|---|---|---|
| `chunk_bytes`, `total_chunks`, `segment_chunks`, `run_chunks`, `pass_room`, `segments`, `reserved`, `held_bytes`, `fire_chunks`, `outside_bytes`, `host_chunks`, `disk_chunks` | shard | Account for reservations and storage tiers using device reports. |
| `act_chunks`, `act_replay`, `rs_scratch_per_fire`, `snapshots_per_lane`, `act_span_chunks` | device + shard | Separate logical lifetimes from reserved backing. |
| `shapes`, `rs_compact`, `record_bytes`, `windowed` | state + device | Describe each state slot and its layout. |
| `ring_grows`, `span_backed_on_demand` | device + shard | Separate available mapping mechanisms from allocation policy. |
| `eager_rungs` | device | Retire capture as a gate. Preserve the direct path. |
| `weights` | compiler + shard | Derive reads from the program. Storage decides residency. |

### [engine · SegmentFacts](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/engine/src/chunk.rs#L263)

| Existing fields | Owner | Decision |
|---|---|---|
| `committed`, `growth`, `max` | device + shard | Record actual committed bytes and growth units. |

### [engine · CapacityUpdate](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/engine/src/engine.rs#L510)

| Existing fields | Owner | Decision |
|---|---|---|
| `guest_chunks`, `guest_open`, `host_room`, `max_fire_tokens`, `pinned_pages`, `pressure`, `refused_at`, `target_capacity_pages` | shard → runtime | Report live admission pressure. A budget adjustment leaves the ISA unchanged. |

### [engine · LoadFacts](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/engine/src/load.rs#L338)

| Existing fields | Owner | Decision |
|---|---|---|
| `arena_bytes`, `input_bytes`, `pool_bytes`, `pool_committed_bytes`, `pool_high_water_bytes`, `trace_name`, `weight_bytes`, `weights_from_cache`, `weights_resident` | shard | Report load observations and high-water marks. |

### [engine · FireCeiling](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/engine/src/load.rs#L38)

| Existing fields | Owner | Decision |
|---|---|---|
| `context`, `lanes`, `page_size`, `tokens` | compiler + batch | Publish program and implementation ceilings. |

### [engine · Budgets](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/engine/src/load.rs#L77)

| Existing fields | Owner | Decision |
|---|---|---|
| `buckets`, `context_from`, `max_clips`, `max_context`, `max_images`, `max_lanes`, `max_patches`, `max_tokens`, `max_voxels`, `page_size`, `slots` | bin → shard + runtime | Check requested service bounds against available execution paths. |

### [engine · Residency](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/engine/src/load.rs#L195)

| Existing fields | Owner | Decision |
|---|---|---|
| `device`, `device_kv_budget`, `device_kv_tokens`, `disk_kv_budget`, `disk_kv_dir`, `host_kv_budget`, `host_programs`, `kv_seats`, `pinned_experts`, `weights_held`, `weights_stay` | bin + shard | Supply paths and policy from the entry point. Enforce residency in the shard. |

### [engine · RungFacts](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/engine/src/load/rung.rs#L34)

| Existing fields | Owner | Decision |
|---|---|---|
| `fire_lanes`, `infeasible`, `keys`, `lanes`, `launches`, `padded_rows`, `span_bytes`, `tokens` | compiler + profile | Separate candidate limits from cost estimates. Recheck available storage per attempt. |

### [engine · Available](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/engine/src/host_memory.rs#L37)

| Existing fields | Owner | Decision |
|---|---|---|
| `binding`, `cgroup`, `host` | External operator | Move system pressure policy outside the engine. |

### [engine · Binding](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/engine/src/host_memory.rs#L51)

| Existing fields | Owner | Decision |
|---|---|---|
| `active_file`, `held_file`, `inactive_file`, `limit`, `usage`, `v1` | External operator | Keep raw OS and cgroup accounting with the external budget controller. |

### [engine · ShardFacts](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/engine/src/wire.rs#L332)

| Existing fields | Owner | Decision |
|---|---|---|
| `kind`, `device_facts`, `asynchronous`, `supports_programs`, `supports_channels` | device | Replace generic booleans with actual submission and implementation contracts. |
| `page_size`, `readout_facts`, `loaded`, `fire_ceiling`, `shard_layout` | compiler + device + state + batch | Publish model-specific formats and limits. |
| `cover_fingerprint`, `kernel_consensus_digest`, `committed_covers` | compiler + shard | Verify local implementations and the required cross-rank agreement separately. |
| `skips_measuring`, `measured_at_load` | tools/tune | Remove automatic measurement at load and idle. |
| `supports_peers`, `channel_hold_policy` | comm + shard | Verify channel readiness and retain it through completion. |
| `disk_kv_tier`, `supports_vm_memory`, `vm_packs_records`, `vm_swap_pages`, `vm_host_chunks`, `vm_disk_chunks` | shard + device | Separate storage tier policy from available device mechanisms. |

### [server · NodeFacts](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/server/src/topology.rs#L36)

| Existing fields | Owner | Decision |
|---|---|---|
| `host_id`, `backend_kind`, `device_ordinal`, `p2p_ports`, `interfaces` | cluster + device + comm | Identify participants and validate candidate connections. |
| `usable_device_bytes`, `fire_ceiling` | cluster + shard | Treat placement information as a hint until admission. |

### [server · AutoMemberFacts](https://github.com/pie-project/pie/blob/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/server/src/topology.rs#L50)

| Existing fields | Owner | Decision |
|---|---|---|
| `facts`, `node_name`, `peer_ip`, `shard_key` | cluster → topology | Project selected participants into the logical topology. |
