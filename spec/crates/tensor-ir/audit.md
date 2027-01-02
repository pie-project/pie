# Poem and Eta migration cases

[One graph](README.md) · [Operations](src/operation.rs) · [Acceptance checks](../../checks/README.md)

This inventory covers the 96 Poem and 60 Eta operation variants in Pie
`afa2f16`. Links point to the corresponding source declarations. Each row
is a **pending behavioral comparison**. Grouped names share a check.
An expression describes how to build the result using [ordinary operations](src/operation.rs).
For example, a window is an index expression and attention expands to
the [library body](src/library.rs).

## Decisions and failure tests

| Existing path | Decision and check |
| --- | --- |
| [Operand derives](../../../crates/poem-ir-macros/src/lib.rs) | Retire generated visitors. [Graph checking](src/lib.rs) handles each operation explicitly. Reject an undefined gather mask or a scan body that captures an outer value. |
| [Packing](../../../crates/poem-ir/src/packing.rs) and [read dependencies](../../../crates/poem-exec/src/fire/reach.rs) | Retain row order and conditions in [specialization](../compiler/src/lib.rs). Retire inferred row identities because an equal length can conceal a permutation. Swap result owners and require [rejection](../validator/src/lib.rs). |
| [Guest stages](../../../crates/eta-ir/src/registry.rs) and [tests](../../../crates/eta-ir/tests/eta_ir/) | Move descriptor access to the [host](../inferlet-host/src/lib.rs). Refuse an undeclared output, unauthorized effects and unknown native calls. A full destination must wait for room or fail before publication. Verify read after put, peek versus take and cancellation before publication. |
| [Window and pool](../../../models/deepseek4.poem) | Preserve state versions, partial results and log bases in the graph. Combine only nonempty contributions. Check score capture across head splits including earlier accumulated scores. |
| [CPU](../../../crates/backend-cpu/src/forward/latent.rs) and [SM80](../../../kernels/cuda/attn/compressed/pool_lse_sm80.cu) | Retire unconditional stop at the first negative ID. Use per-entry validity for `[1,-1,2]`. A prefix implementation needs proof of trailing padding. Test repeated index lists separately from set membership. |
| [Existing cover](../../../kernels/cuda/attn/attn.poem) | Move matching and page tables to [compiler](../compiler/src/planning.rs). Remove grouping hints and external covers under a budget smaller than the full score matrix. Reject a fast path that drops a live score output. |
| [Whole-program rows](../../../crates/backend-xla/src/rows.rs) | Check named readout axes in [XLA translation](../compiler-xla/src/lib.rs) and preserve all rank contributions even on an empty rank. Check the [group](../shard/src/group.rs) before any peer starts. |

Compare each call alone, packed and on each rank. Compare ordered access,
effects and ownership exactly. Numerical tolerances apply only where
declared. The [reference](../reference/src/lib.rs) must be independent
of compiler lowering. The [scalar cases](../reference/tests/attention.rs)
exercise that oracle alone.

## Poem

| Existing variants | Destination or expression | What to check |
| --- | --- | --- |
| [`Attn.Plan`](../../../crates/poem-ir/src/ops/attn.rs#L16), [`Attn.MlaPlan`](../../../crates/poem-ir/src/ops/attn.rs#L266) | Move page planning to the compiler. Keep visibility and state in the graph. | Paged lookup tables and execution plans are private to the lowering. |
| [`Attn.Paged`](../../../crates/poem-ir/src/ops/attn.rs#L44) | attention function | Combine causal, ahead, mask, arbitrary ceiling, floor, window, relative bias and block selection. Optional F32 log2(sum(exp(score))). |
| [`Attn.Dense`](../../../crates/poem-ir/src/ops/attn.rs#L84), [`Attn.Ragged`](../../../crates/poem-ir/src/ops/attn.rs#L98), [`Attn.Voxel`](../../../crates/poem-ir/src/ops/attn.rs#L119), [`Attn.VoxelWindow`](../../../crates/poem-ir/src/ops/attn.rs#L148) | attention function | Respect independent Q/K segment boundaries, group masks, clip/frame boundaries and inward-shifted windows. |
| [`Attn.Channel`](../../../crates/poem-ir/src/ops/attn.rs#L172) | transpose + contraction + normalized reduction + contraction | Reduce over each clip within its channel group. F32 scores and softmax. |
| [`Attn.RelPos`](../../../crates/poem-ir/src/ops/attn.rs#L195) | attention function + relative score | Shift per clip. Preserve relative sinusoid, per-head u/v and chunk-left bound. |
| [`Attn.ScoreCapture`](../../../crates/poem-ir/src/ops/attn.rs#L224), [`Attn.ScorePages`](../../../crates/poem-ir/src/ops/attn.rs#L245) | attention function scores + segment reduction | Only capturing lanes. Normalize by global heads. Page bins are logical output boundaries. |
| [`Attn.KvAppend`](../../../crates/poem-ir/src/ops/attn.rs#L253), [`Attn.MlaKvAppend`](../../../crates/poem-ir/src/ops/attn.rs#L313), [`Attn.PoolStateWrite`](../../../crates/poem-ir/src/ops/attn.rs#L414), [`Attn.PoolKvAppend`](../../../crates/poem-ir/src/ops/attn.rs#L451) | state.update | Explicit logical indices, validity and version order. Preserve mask and shared or multiple planes. Remove write-page ABI. |
| [`Attn.MlaAbsorbQ`](../../../crates/poem-ir/src/ops/attn.rs#L284), [`Attn.MlaAbsorbOut`](../../../crates/poem-ir/src/ops/attn.rs#L298) | slice + contraction | Preserve head partition and rounding. |
| [`Attn.MlaPaged`](../../../crates/poem-ir/src/ops/attn.rs#L333) | concat + attention function | K=[latent,rotary], V=latent. Never require materializing expanded K/V. Selection -1 is inactive. |
| [`Attn.IndexTopk`](../../../crates/poem-ir/src/ops/attn.rs#L361) | state.read + contraction + reduction + stable topk | Pooled, BlockMax, PooledTokens differ in current-block inclusion, ranking and expansion to token IDs. |
| [`Attn.IndexBlockMean`](../../../crates/poem-ir/src/ops/attn.rs#L378) | masked state.read + reduce | Only closed boundaries. Ignore invalid lanes before any lookup. |
| [`Attn.PoolBoundary`](../../../crates/poem-ir/src/ops/attn.rs#L399) | map + select | Return lane, boundary and RoPE positions. -1 invalidates all dependent reads. |
| [`Attn.PoolGather`](../../../crates/poem-ir/src/ops/attn.rs#L435) | state.read + normalized reduction | Column-wise softmax over overlapping blocks and score+ape. First block has no predecessor. |
| [`Attn.PoolLse`](../../../crates/poem-ir/src/ops/attn.rs#L470) | attention function with selection | No valid keys means zero output and negative infinity LSE. |
| [`Attn.ReplayFloor`](../../../crates/poem-ir/src/ops/attn.rs#L497) | state.read or state.update | Mark advances past replayed positions. Otherwise read the saved floor. |
| [`Attn.KvEnds`](../../../crates/poem-ir/src/ops/attn.rs#L509) | length of state - 1 | Include the current submission's logical rows. |
| [`Attn.WindowSink`](../../../crates/poem-ir/src/ops/attn.rs#L522) | attention function + score-only sink | Preserve the explicitly supplied terminal position. The sink adds normalization mass but no value. |
| [`Linear.Matmul`](../../../crates/poem-ir/src/ops/linear.rs#L93), [`Linear.BatchedMatmul`](../../../crates/poem-ir/src/ops/linear.rs#L202), [`Linear.MixHeads`](../../../crates/poem-ir/src/ops/linear.rs#L219) | contraction | Explicit batch and contracting axes. Canonical encoded operands, calibration and accumulation precision. MixHeads reduces all heads. |
| [`Linear.RelBias`](../../../crates/poem-ir/src/ops/linear.rs#L107) | contraction + reindex | F32 relative score tensor. |
| [`Linear.MoeRoute`](../../../crates/poem-ir/src/ops/linear.rs#L124) | map + reduce + stable topk + gather | Five score modes. Preserve hash, group eligibility, selection bias, optional sinks, scaling and renormalization. |
| [`Linear.GroupRoutes`](../../../crates/poem-ir/src/ops/linear.rs#L146) | iota + broadcast | One group number per route. |
| [`Linear.MatmulGrouped`](../../../crates/poem-ir/src/ops/linear.rs#L154), [`Linear.IndexedMatmul`](../../../crates/poem-ir/src/ops/linear.rs#L170) | gather + contraction | Select bank and per-expert scales with the same IDs. Exclude masked routes before index use. No physical gather implied. |
| [`Linear.WeightedSum`](../../../crates/poem-ir/src/ops/linear.rs#L189) | cast + multiply + reduce + add + cast | F32 weighted sum including optional shared row, then one rounding. |
| [`Elemwise.Rope`](../../../crates/poem-ir/src/ops/elemwise.rs#L98), [`Elemwise.RopeAxes`](../../../crates/poem-ir/src/ops/elemwise.rs#L134) | reshape + gather + map + concat | Preserve rotary form, partial range, frequencies, scale and positions. No obligatory in-place alias. |
| [`Elemwise.RelativeBucketBias`](../../../crates/poem-ir/src/ops/elemwise.rs#L114) | iota + map + gather | Bidirectional and distance clipping semantics. F32 output. |
| [`Elemwise.Binary`](../../../crates/poem-ir/src/ops/elemwise.rs#L125) | scalar map | Preserve the scalar opcode, including floor-mod, GELU approximation mode and comparisons. |
| [`Elemwise.Unary`](../../../crates/poem-ir/src/ops/elemwise.rs#L148) | map | Preserve the scalar opcode, including floor-mod, GELU approximation mode and comparisons. |
| [`Elemwise.Select`](../../../crates/poem-ir/src/ops/elemwise.rs#L156) | select | Elementwise selection. Does not protect an illegal read or side effect. |
| [`Elemwise.Fill`](../../../crates/poem-ir/src/ops/elemwise.rs#L167) | constant + broadcast | F32 output dependent on the reference row count. |
| [`Elemwise.Cast`](../../../crates/poem-ir/src/ops/elemwise.rs#L176) | cast | Explicit dtype change with rounding and overflow. |
| [`Elemwise.Reduce`](../../../crates/poem-ir/src/ops/elemwise.rs#L183) | reduce | F32 accumulation and result. Row, head and stride are reshape and axis choices. |
| [`Elemwise.Iota`](../../../crates/poem-ir/src/ops/elemwise.rs#L192) | iota | Preserve requested result dtype. |
| [`Elemwise.Peer`](../../../crates/poem-ir/src/ops/elemwise.rs#L200) | gather | Within-row indexing. |
| [`Gather.Embed`](../../../crates/poem-ir/src/ops/gather.rs#L16) | gather + map + reshape | Repeated IDs. Preserve weights, scales, concatenation and canonical grouped decoding. |
| [`Gather.SplitHeads`](../../../crates/poem-ir/src/ops/gather.rs#L32), [`Gather.SplitQkvPadded`](../../../crates/poem-ir/src/ops/gather.rs#L46), [`Gather.SplitCols`](../../../crates/poem-ir/src/ops/gather.rs#L60) | reshape + slice + pad | Distinct widths and per-head zero tails. Variadic outputs. |
| [`Gather.GroupRows`](../../../crates/poem-ir/src/ops/gather.rs#L68), [`Gather.GroupFirst`](../../../crates/poem-ir/src/ops/gather.rs#L80) | gather + offsets + masked gather | Use segment offsets with group/lane indirection. Missing first row returns zero. |
| [`Gather.ConcatCols`](../../../crates/poem-ir/src/ops/gather.rs#L93) | concat | Logical axis concatenation. |
| [`Gather.Rows`](../../../crates/poem-ir/src/ops/gather.rs#L100), [`Gather.PackRows`](../../../crates/poem-ir/src/ops/gather.rs#L176), [`Gather.UnpackRows`](../../../crates/poem-ir/src/ops/gather.rs#L184) | gather / inverse permutation | Preserve logical row provenance including repeated selections. Pure layout-only packing can move below the graph. |
| [`Gather.SegmentPool`](../../../crates/poem-ir/src/ops/gather.rs#L113) | segmented reduce or masked gather | First, last or mean per seated lane. Empty segment gives F32 zeros. |
| [`Gather.Slice`](../../../crates/poem-ir/src/ops/gather.rs#L124), [`Gather.Transpose`](../../../crates/poem-ir/src/ops/gather.rs#L134) | slice / transpose | Logical shape transformation. Avoid requiring a copy. |
| [`Gather.ScatterLiveRows`](../../../crates/poem-ir/src/ops/gather.rs#L146) | masked scatter.set | Skip negative routes and rows after a fold. Preserve unrelated destinations. |
| [`Gather.PoolRows`](../../../crates/poem-ir/src/ops/gather.rs#L159), [`Gather.MergeRows`](../../../crates/poem-ir/src/ops/gather.rs#L169) | reshape + optional reduce | Merge or average groups of side squared patches. |
| [`Gather.Pixels`](../../../crates/poem-ir/src/ops/gather.rs#L195), [`Gather.GridTaps`](../../../crates/poem-ir/src/ops/gather.rs#L208) | reindex + map + gather | Explicit pixel order, normalization, repetition, interpolation coordinates, clamping and zero-padding. |
| [`Gather.NgramIds`](../../../crates/poem-ir/src/ops/gather.rs#L229) | state.read + segmented scan + state.update | Exact wrapping U64 multiply and XOR, unsigned remainder, raw-ID history, optional I64 remapping and EOS boundaries. |
| [`Collective.AllReduce`](../../../crates/poem-ir/src/ops/collective.rs#L27), [`Collective.AllGather`](../../../crates/poem-ir/src/ops/collective.rs#L34), [`Collective.ReduceScatter`](../../../crates/poem-ir/src/ops/collective.rs#L41) | collective | Ordered group effects. Logical axes and operators. Physical aliasing is separate. |
| [`Collective.Send`](../../../crates/poem-ir/src/ops/collective.rs#L50), [`Collective.Recv`](../../../crates/poem-ir/src/ops/collective.rs#L59) | send / receive | Preserve peer, tag, order and effect even when no tensor is returned. |
| [`Collective.Dispatch`](../../../crates/poem-ir/src/ops/collective.rs#L81), [`Collective.Combine`](../../../crates/poem-ir/src/ops/collective.rs#L110) | routed exchange + gather/scatter | One token per destination rank, distinct top-k contributions. Variable counts, worst-case skew, padding, origin and inverse route. |
| [`Sampling.Argmax`](../../../crates/poem-ir/src/ops/sampling.rs#L12) | stable topk(k=1) | First index wins ties. Multiple inputs have one index each. |
| [`Sampling.TopK`](../../../crates/poem-ir/src/ops/sampling.rs#L20) | stable topk | Descending. First index wins ties. F32 values and I32 indices. |
| [`Sampling.MarkovWalk`](../../../crates/poem-ir/src/ops/sampling.rs#L34), [`Sampling.SelectorWalk`](../../../crates/poem-ir/src/ops/sampling.rs#L61) | segmented scan + gather + contraction + argmax | Carry previous choice per block. Selector skips prefix with -1. No autonomous generation loop. |
| [`Ssm.CausalConv1d`](../../../crates/poem-ir/src/ops/ssm.rs#L33) | state.read + window + contraction + state.update | Raw input history, dilation, per-row dynamic coefficients and optional bias. Preserve Plain, Residual and Silu distinctions. |
| [`Ssm.DynConv`](../../../crates/poem-ir/src/ops/ssm.rs#L63) | window + map + reduce | Per-row taps, block-local zero boundary and side-specific filters. No persistent state. |
| [`Ssm.GatedDelta`](../../../crates/poem-ir/src/ops/ssm.rs#L89), [`Ssm.Kda`](../../../crates/poem-ir/src/ops/ssm.rs#L111), [`Ssm.Mamba2`](../../../crates/poem-ir/src/ops/ssm.rs#L137) | segmented scan with explicit carry + state.read/update | Ordered recurrence. Preserve F32 carry where required, once-per-row decay, within-row update order, reset, state-store rounding and outputs. |
| [`Conv.Grid`](../../../crates/poem-ir/src/ops/conv.rs#L468), [`Conv.Cells`](../../../crates/poem-ir/src/ops/conv.rs#L660) | shape algebra + iota + map | Preserve clip geometry, explicit coordinates, offset and patch or token fallback. |
| [`Conv.Conv3d`](../../../crates/poem-ir/src/ops/conv.rs#L475) | window + contraction + optional state access | Explicit asymmetric padding, dilation, causal time, per-axis pad mode, groups and carried frames. |
| [`Conv.GroupNorm`](../../../crates/poem-ir/src/ops/conv.rs#L506) | segmented reduce + map | Per clip and group, epsilon, learned affine and optional SiLU. |
| [`Conv.Upsample`](../../../crates/poem-ir/src/ops/conv.rs#L522), [`Conv.ResizeBilinear`](../../../crates/poem-ir/src/ops/conv.rs#L537) | reindex + gather + optional weighted reduce | Keep first frame and coordinate convention. |
| [`Conv.PixelShuffle`](../../../crates/poem-ir/src/ops/conv.rs#L548), [`Conv.PixelUnshuffle`](../../../crates/poem-ir/src/ops/conv.rs#L560), [`Conv.Patchify`](../../../crates/poem-ir/src/ops/conv.rs#L635), [`Conv.Unpatchify`](../../../crates/poem-ir/src/ops/conv.rs#L646) | reshape + transpose + slice | Segment-local grid transforms including temporal trim. |
| [`Conv.AvgDown`](../../../crates/poem-ir/src/ops/conv.rs#L571), [`Conv.MaxDown`](../../../crates/poem-ir/src/ops/conv.rs#L586) | window + reduce | Preserve grouping and time boundary. Front padding must not win max. |
| [`Conv.Windows`](../../../crates/poem-ir/src/ops/conv.rs#L601), [`Conv.Unwindows`](../../../crates/poem-ir/src/ops/conv.rs#L614) | reindex + masked gather/scatter | Shift, align and pad windows. Preserve actual offsets and inverse mapping. |
| [`Conv.CacheStore`](../../../crates/poem-ir/src/ops/conv.rs#L624) | state.update + identity | Retain the final frames per clip. The write remains live even with no data consumers. |

## Eta

| Existing variants | Destination or expression | What to check |
| --- | --- | --- |
| [`Map.Exp`](../../../crates/eta-ir/src/op.rs#L37), [`Map.Log`](../../../crates/eta-ir/src/op.rs#L38), [`Map.Neg`](../../../crates/eta-ir/src/op.rs#L39), [`Map.Recip`](../../../crates/eta-ir/src/op.rs#L40), [`Map.Abs`](../../../crates/eta-ir/src/op.rs#L45), [`Map.Sign`](../../../crates/eta-ir/src/op.rs#L46), [`Map.Sin`](../../../crates/eta-ir/src/op.rs#L41), [`Map.Cos`](../../../crates/eta-ir/src/op.rs#L42), [`Map.Sqrt`](../../../crates/eta-ir/src/op.rs#L43), [`Map.Rsqrt`](../../../crates/eta-ir/src/op.rs#L44), [`Map.Add`](../../../crates/eta-ir/src/op.rs#L52), [`Map.Sub`](../../../crates/eta-ir/src/op.rs#L53), [`Map.Mul`](../../../crates/eta-ir/src/op.rs#L54), [`Map.Div`](../../../crates/eta-ir/src/op.rs#L55), [`Map.MaxElem`](../../../crates/eta-ir/src/op.rs#L56), [`Map.MinElem`](../../../crates/eta-ir/src/op.rs#L57), [`Map.Rem`](../../../crates/eta-ir/src/op.rs#L58) | scalar map | Scalar or equal shape for binary ops. Mixed BF16/F32 floats compute in F32, round to BF16 at the declared boundary. |
| [`Map.Cast`](../../../crates/eta-ir/src/op.rs#L47) | cast | BF16 rounds ties to even and preserves NaNs. |
| [`CompareLogic.Gt`](../../../crates/eta-ir/src/op.rs#L60), [`CompareLogic.Ge`](../../../crates/eta-ir/src/op.rs#L61), [`CompareLogic.Eq`](../../../crates/eta-ir/src/op.rs#L62), [`CompareLogic.Ne`](../../../crates/eta-ir/src/op.rs#L63), [`CompareLogic.Lt`](../../../crates/eta-ir/src/op.rs#L64), [`CompareLogic.Le`](../../../crates/eta-ir/src/op.rs#L65), [`CompareLogic.And`](../../../crates/eta-ir/src/op.rs#L66), [`CompareLogic.Or`](../../../crates/eta-ir/src/op.rs#L67), [`CompareLogic.Not`](../../../crates/eta-ir/src/op.rs#L68) | scalar map | Bool result. Preserve operand type checks. |
| [`Choice.Select`](../../../crates/eta-ir/src/op.rs#L70) | select | Bool predicate. Scalar or same-shape operands. Preserve mixed BF16/F32 semantics. |
| [`ReduceScan.ReduceSum`](../../../crates/eta-ir/src/op.rs#L76), [`ReduceScan.ReduceMax`](../../../crates/eta-ir/src/op.rs#L77), [`ReduceScan.ReduceMin`](../../../crates/eta-ir/src/op.rs#L78) | reduce | Last axis. Accumulate BF16 inputs in F32 and return F32. |
| [`ReduceScan.ReduceArgmax`](../../../crates/eta-ir/src/op.rs#L79) | reduce(argmax) | Last axis. I32 result. First index of the largest non-NaN value. |
| [`ReduceScan.GumbelArgmax`](../../../crates/eta-ir/src/op.rs#L86) | widen + scale + select + random + argmax | Keep the perturbed scores in F32 even with BF16 input. Use the keyed logical lane. |
| [`Shape.Broadcast`](../../../crates/eta-ir/src/op.rs#L93) | broadcast(axis_map) | Left-aligned expansion. A vector of length M expands along axis 0 of [M,N]. |
| [`Shape.Reshape`](../../../crates/eta-ir/src/op.rs#L97) | reshape | Preserve element count and logical order. |
| [`Shape.Transpose`](../../../crates/eta-ir/src/op.rs#L101) | permute(1,0) | Rank two in ETA. |
| [`ReduceScan.CumSum`](../../../crates/eta-ir/src/op.rs#L103), [`ReduceScan.CumProd`](../../../crates/eta-ir/src/op.rs#L104) | scan | Inclusive last-axis. BF16 prefixes round individually, the running accumulator remains F32. |
| [`Order.SortDesc`](../../../crates/eta-ir/src/op.rs#L106), [`Order.TopK`](../../../crates/eta-ir/src/op.rs#L107) | order(descending, limit) | Values and U32 indices. TopK keeps exactly k per row. SortDesc keeps the entire vector. |
| [`Linear.MatMul`](../../../crates/eta-ir/src/op.rs#L116) | contract | Rank two. F32 accumulation and output. |
| [`Order.PivotThreshold`](../../../crates/eta-ir/src/op.rs#L111) | order + gather/scan + compare + inverse permutation | Scalar or row threshold. RankLe includes ties, excludes NaN and handles k=0. CummassLe uses exclusive F32 mass < p. ProbGe tests ≥. |
| [`Index.Gather`](../../../crates/eta-ir/src/op.rs#L118) | gather(axis=0) | Out-of-bounds reads return zero. |
| [`Index.GatherRow`](../../../crates/eta-ir/src/op.rs#L122) | gather(axis=1, batch_dims=1) | Out-of-bounds reads return zero. |
| [`Index.ScatterAdd`](../../../crates/eta-ir/src/op.rs#L126), [`Index.ScatterSet`](../../../crates/eta-ir/src/op.rs#L131) | scatter(add or set) | Ignore out-of-bounds writes. Reference loop overwrites in index order for set. BF16 add rounds once. |
| [`Leaf.Iota`](../../../crates/eta-ir/src/op.rs#L136) | iota | Start at zero and return U32. |
| [`Choice.MaskApply`](../../../crates/eta-ir/src/op.rs#L139) | unpack + select | U32 packed mask, least significant bit first. False maps to negative infinity. |
| [`Index.CausalMask`](../../../crates/eta-ir/src/op.rs#L143), [`Index.SlidingWindowMask`](../../../crates/eta-ir/src/op.rs#L147), [`Index.SinkWindowMask`](../../../crates/eta-ir/src/op.rs#L152) | iota + compare + logic | Honor absolute positions, window and sinks. Avoid arithmetic wraparound. |
| [`Sampling.Rng`](../../../crates/eta-ir/src/op.rs#L158), [`Sampling.RngKeyed`](../../../crates/eta-ir/src/op.rs#L163) | random(distribution, seed, logical indices) | Stream + seed and explicit U32[2] key/counter differ. Uniform, Gumbel, Normal. Preserve lane mapping. |
| [`Leaf.Const`](../../../crates/eta-ir/src/op.rs#L35) | constant | F32, I32, U32, Bool. A BF16 conversion requires a cast. |
| [`Channel.ChanTake`](../../../crates/eta-ir/src/op.rs#L169) | Channel.take | Advance only on commit. Distinct from read. Retain even if the value dies. |
| [`Channel.ChanRead`](../../../crates/eta-ir/src/op.rs#L170) | Channel.peek | Observe the visible version without advancing the head. Preserve ordered channel effects at the boundary. |
| [`Channel.ChanPut`](../../../crates/eta-ir/src/op.rs#L171) | Channel.put | Zero tensor results. Pending values are visible in the same step. Publish on commit. |
| [`Intrinsic.Output`](../../../crates/eta-ir/src/op.rs#L178) | Host binds model result as epilogue input | Named output and lane. Validate dtype, extent and availability. |
| [`Intrinsic.KernelCall`](../../../crates/eta-ir/src/op.rs#L184) | Retire the tag. No guest authority to install native code. | Declared on the wire. The current validator rejects all names. |
| [`Intrinsic.SinkCall`](../../../crates/eta-ir/src/op.rs#L190) | Host binds typed model input or ordered effect | Prologue only. Keep attn_page_mask and minference_sparse. Reject lora because calls cannot select weights. |
