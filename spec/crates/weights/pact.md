# PACT coverage and acceptance cases

[Public boundary](README.md) · [Pie ownership audit](checkpoint.md) · [Legacy expressions](../../../crates/checkpoint/src/contract.rs)

The tables describe required behavior. Legacy tests provide examples and
oracles. They exercise the existing implementation. The new planner, full
proof, executor and device performance remain unverified sketches.

## Values and storage

| Existing capability | Where it belongs | Acceptance case |
| --- | --- | --- |
| Src, SrcIdx, Out, inferred types and tied weights | [Definitions](src/algebra.rs) use exact names, ordered families, private references and explicit sharing. Resolve inferred dimensions when authoring the typed contract. | Reject cycles, missing members and ambiguous keys. Share a [view of a view](../../../crates/checkpoint/tests/checkpoint/a_view_of_a_view_windows_the_buffer_beneath.rs) through its final reader. |
| Fill, Const and logical padding | Zero or typed literal expressions, including repeated nonzero patterns. The importer supplies release-specific literals. | [Join constants](../../../crates/checkpoint/tests/checkpoint/a_constant_lands_as_the_bytes_it_carries.rs) and stored values. Poison physical tails and check zero separately. |
| Slice, Select, Stride, Gather, Concat, reshape, transpose | Static coordinate expressions and disjoint assembly windows. Preserve order and multiplicity even for computed inputs. | [Reverse and swap](../../../crates/checkpoint/tests/checkpoint/a_computed_buffer_permuted_lands_as_one_gather.rs) a padded intermediate. Keep a [broadcast](../../../crates/checkpoint/tests/checkpoint/a_broadcast_gather_lands_as_one_gather_write.rs) compact. |
| Shard, replicated heads, Experts, pre-fused sources | Author checked segment slices or static cyclic gathers. Source pieces identify original and local boxes. Pie checks graph intent upstream. | [Split Q and replicate K/V](tests/contract.rs). For 512 experts and 160 slots, rank 3 gets 480–511 followed by 0–127. Reject a flat split of declared QKV. |
| Transmute | Admit packed raw bytes in the provider. Use reshape for the same fields and [whole-group permutation](../../../crates/poem/src/import.rs#L2472) for word-based gathers. Explicitly convert a changed encoding. | Reject cuts through a group. Move the matching gain and bias with every reordered group. No arbitrary reinterpretation of canonical values. |
| ScaleG, offset, companion planes | Attach already encoded fields with exact roles and original grids. Distinguish a bias from a zero point. | [Verify FP8 companions](../../../crates/checkpoint/tests/checkpoint/fp8_codes_are_read_out_only_under_their_factors.rs). A g16 view of [8,24) needs two gains. Reject a standalone image that silently restarts that grid. |
| Cast, quantize, decode, transcode, Repack | Explicit conversion and [guarded lowering](src/compile.rs). Repacking preserves exact field bits. Reorder a joined tile only once. | [Two 320-row chunks](../../../crates/checkpoint/tests/checkpoint/a_pre_sharded_fp8_weight_reads_each_chunk_under_its_own_factors.rs) need six 128-row scale blocks. Row 320 uses block 3. Check [range encoding](../../../crates/checkpoint/tests/checkpoint/an_encode_by_ranges_lands_what_a_whole_one_lands.rs) against the full result. |
| Unary, arithmetic scale, Bias, Sum, Coded | Typed unary and reduction expressions, ordered multi-input operations with [trusted rules](src/plan.rs). Importers author model recipes and supply codec semantics. | [WeightNorm](../../../crates/checkpoint/tests/checkpoint/a_sum_keeps_its_axes_and_scales_through_them.rs) requires a full reduction even for one row. [Interleave](../../../crates/checkpoint/tests/checkpoint/two_computed_halves_interleave_a_block_at_a_time.rs) two different values computed from one source. Test [coded inputs](../../../crates/checkpoint/tests/checkpoint/a_release_s_own_codes_read_out_as_values.rs) and [integer remainder](../../../crates/checkpoint/tests/checkpoint/a_remainder_folds_ids_exactly.rs). |

## Planning, verification and delivery

| Capability | Required check |
| --- | --- |
| Format admission and parameter registration | Use [admitted declarations](src/sources.rs) only. Fail closed on invalid file length, shape products, indices and duplicates. Match the complete verified output table to the framework's registered names, types, layouts and slot bounds before allocation. Python and C bindings can perform this comparison without interpreting steps. |
| Affine pushdown, split, extent folding and indexed copies | Move factors in lockstep. Decode independent legs before joining, reduce over complete target groups and check rounding against the stored scale. Verify a merged byte run against both sets of original piece boundaries. |
| Bank, order, coalesce and color | Group compatible rows, order free slots by file offset and pipeline bounded transfers. Delay a DMA reader to catch premature staging reuse. Check peak host and device memory including all live views and workspace. |
| Indexed template verification | Validate the common body once. Fault one instance's file offset, slot or scratch lifetime. Expand exceptions. Compare coverage, memory, time and transfer count to the flat plan on repeated experts. No speedup is assumed. |
| [Independent validation](src/validate.rs) | Mutate a valid plan to drop a repeated output, swap direct sources, leave a hole, reorder initialization, overlap live storage, change factor roles or escape a parent. Reject before I/O. An incorrect author-supplied key still needs an independent model oracle. |
| Packed writes, borrowed views and aliases | Check every field including trits and shared factors. Preserve a live neighboring nibble or refuse. Reject an unplanned in-place swap, scratch finalization and overwriting a tied output. See [delivery checks](README.md#delivery-acceptance-cases). |
| Single arena, held slots and streams | Compare [held and reordered slots](../../../crates/checkpoint/tests/checkpoint/a_checkpoint_written_over_held_planes_lands_where_they_lie.rs) with a fresh load. A [six-bank stream](../../../crates/checkpoint/tests/checkpoint/a_widened_bank_holds_one_tensor_at_a_time.rs) must respect the one-bank temporary bound. Abort a sink before final commit. |
| RL refit and stateless reload | Supply staged trainer buffers by rank and snapshot. Compare TP8 to TP4 remapping with a checkpoint round trip. Require one consistent source per demanded coordinate and exactly one producer per output field. Reject mixed steps, missing pieces and lossy inversions. Permit pre-quantized sources under their own encoding. |
| [Live submission](src/execute.rs) | Substitute another owner with equal local IDs or another base address at equal capacity. Cancel during an upload and retry. Ensure stale completion cannot publish or free a newer generation. Leave distributed activation and transport with the caller. |

## Executable draft checks

[Contract tests](tests/contract.rs) exercise replica arithmetic, cyclic expert slots, prohibited
conversions, duplicate names and rank mismatches. The [validator test](src/validate.rs)
mutates the output table without changing source demand. A separate submission fixture rejects a different owner, generation, environment or resource failure before dispatch. The [schema check](src/compile.rs) excludes payload access. The [submission
compile-fail case](src/execute.rs) prevents starting an unchecked schedule.
[Shard tests](../shard/src/storage/weights_io.rs) cover a refused batch,
a possible start followed by failure and incomplete writes.
The optional adapter has separate [delivery checks](README.md#delivery-acceptance-cases).
