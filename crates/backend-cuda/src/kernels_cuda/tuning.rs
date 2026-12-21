//! The hardware-dependent decisions the CUDA kernels read, and [`Tuning`]:
//! the values one load runs under.

use profile::{Decision, Profile, Registry};

/// The same for mxfp4 banks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.mxfp4_grouped", flag, default = true, tune = search)]
pub struct MoeMxfp4Grouped;

/// Whether the grouped mxfp4 kernel multiplies bf16 rows with tensor cores
/// (WMMA) rather than the scalar grouped kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.mxfp4_wmma", flag, default = true, tune = search)]
pub struct MoeMxfp4Wmma;

/// Whether routed matmuls (bf16 banks, and 4-bit ones against bf16
/// activations) run on the grouped tcgen05 GEMM where the device has it.
/// Off but where a chip's profile turns it on (B200's): its plans assume
/// B200's shared memory and SM count.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.tc5", flag, default = false, tune = search)]
pub struct MoeTc5;

/// The fewest tokens a fire routes on the tcgen05 GEMM; narrower fires keep
/// their GEMV or grouped kernel (unless their routes pass the GEMV's grid).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.tc5_from", constant(range(1..=65_536)), default = 16, tune = search)]
pub struct MoeTc5From(pub u32);

/// The most routes a routed mxfp4 select (bf16 activations) runs on the
/// register-dequant MMA kernel with; 0 (never) but where a chip's profile
/// says (B200's).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.mxfp4_mma_until", constant(range(0..=16_777_216)), default = 0, tune = search)]
pub struct MoeMxfp4MmaUntil(pub u32);

/// The routes a routed NVFP4 select of bf16 activations (W4A16) runs on the
/// register-dequant MMA kernel from and up to (each expert's rows
/// dequantized in registers on mma.sync); never (until 0) but where a
/// chip's profile says (B200's).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.nvfp4_mma_until", constant(range(0..=65_536)), default = 0, tune = search)]
pub struct MoeNvfp4MmaUntil(pub u32);

/// The most rows a router's product and its top-k run as one tcgen05 launch
/// (`linear/moe/route_sm100.cu`, sm_100a: the K split over a cluster, its
/// partials met in shared memory, the logits never stored) rather than the
/// product and the router apart. 0 never does.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.gate_tc5_until", constant(range(0..=65_536)), default = 0, tune = search)]
pub struct MoeGateTc5Until(pub u32);

/// The fewest routes of [`MoeNvfp4MmaUntil`]'s span.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.nvfp4_mma_from", constant(range(1..=65_536)), default = 1, tune = search)]
pub struct MoeNvfp4MmaFrom(pub u32);

/// The most output rows (a launch's tokens) a split tcgen05 GEMM sums in the
/// tile's last split to land (a per-tile count, the same bits as the
/// finalize launch it replaces); wider launches keep the finalize, whose
/// many blocks share the sum one split's CTA would walk alone. 0 never.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.gemm.tc5_split_tickets", constant(range(0..=65536)), default = 0, tune = search)]
pub struct GemmTc5SplitTickets(pub u32);

/// The most rows (2..=16) a dense bf16 product may time the few-rows kernel
/// for, one launch streaming the weight's rows, beside cuBLAS's algorithms
/// (a decode's narrow projections run split along K in two launches there).
/// 0 never tries it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.gemm.rows_m", constant(range(0..=16)), default = 0, tune = search)]
pub struct GemmRowsM(pub u32);

/// The most rows an anchored region (a projection with its epilogue fused)
/// streams on the CUDA-core skeletons (the gemv's, one to eight rows, and the
/// rows skeleton's, to 16); more run the tensor-core skinny skeleton or
/// cuBLASLt (the epilogue on the unfused leg where it does not fuse). Each
/// streaming skeleton reads the weight once, but its FMAs grow with the rows:
/// on an H100 Gemma 4 26B-A4B's projections at 8 rows ran 2 to 2.5 times
/// their one-row time there, past what cuBLASLt takes to stream them. 16
/// keeps both skeletons at every count of rows they cover.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.gemm.streamed_until", constant(range(1..=16)), default = 16, tune = search)]
pub struct GemmStreamedUntil(pub u32);

/// The fewest rows a dense bf16 product runs on `cublasGemmEx`'s own
/// algorithm with a split's partials summed in bf16, as torch's default
/// lets cuBLAS: a prefill's wide products on an Ada's GeForce tensor cores
/// then take the split tiles. 0 never: every split summed in f32.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.gemm.bf16_split_from", constant(range(0..=65536)), default = 0, tune = search)]
pub struct GemmBf16SplitFrom(pub u32);

/// Programmatic dependent launch: a kernel that opts in (it waits on its
/// predecessor in-kernel before reading what that one wrote) launches while
/// the stream's previous kernel finishes, its launch latency hidden. Off but
/// where a chip's profile turns it on (sm_90 and later only).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.pdl", flag, default = false, tune = search)]
pub struct KernelPdl;

/// The P tiles a dense tcgen05 GEMM's raster band walks Q together over:
/// a wave shares both operands' tiles in L2. 8 but where a chip's profile
/// says.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.gemm.tc5_raster", constant(range(1..=64)), default = 8, tune = search)]
pub struct GemmTc5Raster(pub u32);

/// What a K-splitting cuBLASLt algorithm's own reduce launch costs a
/// captured step past its lone timing, in ns, charged to it (and to
/// `cublasGemmEx`, which may split) when a dense bf16 product's tactic is
/// timed; split algorithms reduced in place (one launch) join the timing.
/// 0 (charge nothing) but where a chip's profile says (B200's).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.gemm.split_launch_ns", constant(range(0..=100_000)), default = 0, tune = search)]
pub struct GemmSplitLaunchNs(pub u32);

/// The fewest rows a dense bf16 product charges a K-splitting algorithm
/// its reduce launch at (`kernel.gemm.split_launch_ns`); fewer are timed as
/// they run alone. 0 charges every product.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.gemm.split_launch_from", constant(range(0..=65536)), default = 0, tune = search)]
pub struct GemmSplitLaunchFrom(pub u32);

/// The fewest tokens a W4A4 routed MLP keeps its rows by expert from the
/// gate-up select to the weighted sum with (its GLU landing the down leg's
/// NVFP4 operand from the gate-up epilogue); never (65 536 past any fire)
/// but where a chip's profile says (B200's).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.w4a4_fused_from", constant(range(1..=65_536)), default = 65_536, tune = search)]
pub struct MoeW4a4FusedFrom(pub u32);

/// The fewest waves of units a swapped grouped tcgen05 GEMM (a decode's
/// routed experts) spans before it deals them over the fewest CTAs that keep
/// its waves, the same count each, rather than a CTA an SM with the last
/// wave part full (a launch of two waves' short units hides their latency
/// on the SMs it would retire). 0, never, but where a chip's profile says.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.even_waves_from", constant(range(0..=64)), default = 0, tune = search)]
pub struct MoeEvenWavesFrom(pub u32);

/// Whether a grouped tcgen05 GEMM's shared memory holds its routing for the
/// bank's experts alone rather than the most a launch routes (1028), the
/// room going to the ring: Muse Spark's bs64 W4A4 down leg takes a fourth
/// stage. Off but where a chip's profile turns it on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.routes_sized", flag, default = false, tune = search)]
pub struct MoeRoutesSized;

/// Whether a prefill's bf16 select on Hopper lands its weight rows by TMA
/// (`moe_select_bf16_wstma`) rather than by its producer's copies
/// (`moe_select_bf16_wsgemm`): the same grid, epilogue and output.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.select_bf16_tma", flag, default = true, tune = search)]
pub struct MoeSelectBf16Tma;

/// The most tokens a routed MLP's normed gather (Muse Spark's routes, each
/// normed under its scale before the weighted sum) takes with eight routes in
/// flight a round rather than two: a decode's few row blocks leave the
/// multiprocessors idle, so a deeper batch pays fewer rounds of load and
/// block sum (the same bits: each route's sum is its own, the routes added
/// in order). 0, never, but where a chip's profile says.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.gather_ahead_until", constant(range(0..=65_536)), default = 0, tune = search)]
pub struct MoeGatherAheadUntil(pub u32);

/// The fewest rows the fused qkv norm, rotation and KV write takes a block a
/// row (a warp a head below): 64 but where a chip's profile says (B200's,
/// where 64 decode rows' blocks leave most SMs idle).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.attn.qkv_rows_from", constant(range(1..=65_536)), default = 64, tune = search)]
pub struct AttnQkvRowsFrom(pub u32);

/// Whether a narrow W4A4 routed MLP lays its routes out and quantizes their
/// rows in one launch. Off but where a chip's profile turns it on (B200's).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.w4a4_fused_layout", flag, default = false, tune = search)]
pub struct MoeW4a4FusedLayout;

/// Whether a KDA prefill walks its chunks on the tensor cores (a chunk's
/// update directions in parallel, then the state chunk by chunk) instead of
/// a row at a time. Off but where a chip's profile turns it on (B200's): it
/// asks a block for 219 KiB of shared memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.ssm.kda_chunked", flag, default = false, tune = search)]
pub struct SsmKdaChunked;

/// Whether a KDA decode step reads its packed rows itself (a block a row,
/// head and slice of the state's value rows normalizing its query and key
/// and forming its gates) instead of staging them in two launches first.
/// Off but where a chip's profile turns it on (B200's).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.ssm.kda_step_fused", flag, default = false, tune = search)]
pub struct SsmKdaStepFused;

/// The most routes a routed MLP runs as the mega-MoE (`linear::moe::mega`:
/// the gate-up product, GLU, down product and fold in one persistent
/// launch); none (0) but where a chip's profile says (B200's).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.mega_until", constant(range(0..=65_536)), default = 0, tune = search)]
pub struct MoeMegaUntil(pub u32);

/// The fewest routes a bf16 routed MLP runs as the mega-MoE (up to
/// `kernel.moe.mega_until`): fewer stream their banks faster apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.mega_bf16_from", constant(range(0..=2048)), default = 0, tune = search)]
pub struct MoeMegaBf16From(pub u32);

/// The fewest tokens a W4A8 routed MLP (MXFP4 banks against e4m3
/// activations) keeps its rows by expert from the gate-up select to the
/// weighted sum with (its GLU landing the down leg's e4m3 operand from the
/// gate-up epilogue); never (65 536 past any fire) but where a chip's
/// profile says (B200's).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.w4a8_fused_from", constant(range(1..=65_536)), default = 65_536, tune = search)]
pub struct MoeW4a8FusedFrom(pub u32);

/// The prefill rows from which a latent attention's prefill runs expanded
/// (its latent rows through `kv_b` into a key and value head a query head,
/// then a dense prefill at those widths, as vLLM's MLA prefill runs) in
/// place of its absorbed scoring; never (65 536 past any fire) but where a
/// chip's profile says (B200's). Below it the expansion of every cached row
/// costs more than the absorbed scoring saves.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.mla.expanded_from", constant(range(1..=65_536)), default = 65_536, tune = search)]
pub struct MlaExpandedFrom(pub u32);

/// The rows up to which a 128x128-block FP8 projection runs as a GEMV over
/// bf16 activations (`fp8_block_gemv`, the codes streamed once) rather than
/// quantizing them for the tcgen05 GEMM; none (0) but where a chip's profile
/// says (B200's).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.gemm.fp8_gemv_until", constant(range(0..=64)), default = 0, tune = search)]
pub struct GemmFp8GemvUntil(pub u32);

/// Whether a block-FP8 dense projection read at bf16 activations (no
/// tcgen05) keeps a bf16 copy widened once at load beside its codes: a
/// batch's rows run cuBLAS on it, a decode's few the codes (half the bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.gemm.fp8_shadow", flag, default = false, tune = search)]
pub struct GemmFp8Shadow;

/// The fewest rows a block-FP8 dense projection read at bf16 activations
/// runs W8A8 on an Ada's wide fp8 tiles with (`matmul_fp8_w8a8_wide`, the
/// rows quantized to e4m3 in 1x128 blocks), ahead of the bf16 copy
/// (`kernel.gemm.fp8_shadow`). 0: never.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.gemm.fp8_wide_from", constant(range(0..=65_536)), default = 0, tune = search)]
pub struct GemmFp8WideFrom(pub u32);

/// Whether a block-FP8 dense projection (no tcgen05) keeps its 128x128
/// exponents spread over 1x32 blocks, laid once at load, so a batch's rows
/// run cuBLASLt's MXFP8 GEMM on the same codes (sm_120).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.gemm.fp8_mx", flag, default = false, tune = search)]
pub struct GemmFp8Mx;

/// The most rows a dense fp8b128 projection runs on the mma.sync fp8
/// kernel (`moe::dense_fp8_shape` says where it leads, in which CTA
/// shape), its rows quantized in the same launch. 0: never.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.gemm.fp8_mma_gemv_until", constant(range(0..=8)), default = 0, tune = search)]
pub struct GemmFp8MmaGemvUntil(pub u32);

/// The widest K a dense fp8b128 projection takes the mma.sync fp8 kernel at
/// (`kernel.gemm.fp8_mma_gemv_until`); wider, its few CTAs each walk K too
/// long and the tcgen05 GEMM leads (GLM-5.3's 6144-wide q_a, kv_a and indexer
/// key at bs8, 12 us each). 0: any K.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.gemm.fp8_mma_k_until", constant(range(0..=1_048_576)), default = 0, tune = search)]
pub struct GemmFp8MmaKUntil(pub u32);

/// Whether AttnRes's blend and the RMS norm of its row run as one pass
/// (`res_blend_norm`, 512 threads a row, the row in registers). Off but
/// where a chip's profile turns it on (B200's).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.attn_res.fused_norm", flag, default = false, tune = search)]
pub struct AttnResFusedNorm;

/// The fewest routes a routed mxfp4 select runs on the register-dequant MMA
/// kernel with (up to `kernel.moe.mxfp4_mma_until`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.mxfp4_mma_from", constant(range(1..=65_536)), default = 64, tune = search)]
pub struct MoeMxfp4MmaFrom(pub u32);

/// The fewest routes an expert averages that a routed mxfp4 select runs on
/// the register-dequant MMA kernel with, past `kernel.moe.mxfp4_mma_from`;
/// fewer keep the grouped kernel (0 any).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.mxfp4_mma_per_from", constant(range(0..=65_536)), default = 0, tune = search)]
pub struct MoeMxfp4MmaPerFrom(pub u32);

/// The most routes an expert averages that an Ada's mxfp4 select runs on
/// the run kernel (`moe_select_mxfp4_mma_run`, 32-route slices) with, past
/// it the staged kernel's 64-route slices.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.mxfp4_run_until", constant(range(1..=65_536)), default = 16, tune = search)]
pub struct MoeMxfp4RunUntil(pub u32);

/// Whether the register-dequant mxfp4 select turns its codes into f16 with
/// the e2m1 converts of the arch-specific Blackwells (`linear/moe_w4_cvt.cuh`)
/// rather than bf16 by integer ops. Off but where a chip's profile says.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.mxfp4_cvt", flag, default = false, tune = search)]
pub struct MoeMxfp4Cvt;

/// Whether a W4A16 MXFP4 routed MLP on the tcgen05 grouped GEMM multiplies
/// in fp16: its activations land as fp16, its e2m1 weights dequantize to fp16
/// by one convert a pair (bf16 takes byte permutes), the same products where
/// the values sit in fp16's range.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.mxfp4_f16", flag, default = false, tune = search)]
pub struct MoeMxfp4F16;

/// The most routes an e2m1-convert select (`kernel.moe.mxfp4_cvt`) splits
/// each work item's K across a cluster of two CTAs for, their sums met in
/// the cluster's shared memory: a fire that few leaves most SMs idle. 0:
/// never.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.mxfp4_cvt_ksplit_until", constant(range(0..=65_536)), default = 0, tune = search)]
pub struct MoeMxfp4CvtKsplitUntil(pub u32);

/// The most routes an expert averages that the register-held mxfp4 select
/// takes; past it, the shared-memory-staged one (16 but where a chip's
/// profile says).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.mxfp4_staged_from", constant(range(0..=65_536)), default = 16, tune = search)]
pub struct MoeMxfp4StagedFrom(pub u32);

/// The most routes an expert averages that the shared-memory-staged mxfp4
/// select (`moe_select_mxfp4_mma_staged`) stages in slices of 32 routes,
/// not 64: past its expert's routes a slice multiplies empty n8 blocks. 0:
/// always 64.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.mxfp4_staged_narrow_until", constant(range(0..=65_536)), default = 0, tune = search)]
pub struct MoeMxfp4StagedNarrowUntil(pub u32);

/// A grouped bf16 projection on routes that send each group to its own
/// plane (DeepSeek-V4's `wo_a`, dequantized at import from the checkpoint's
/// fp8b128) requantized at load to fp8b128, each value exactly the
/// checkpoint's, and run as vLLM runs it: W8A8 against the rows in e4m3
/// 1x128 blocks (a decode's few rows on mma.sync, wider fires on the
/// grouped tcgen05 GEMM). Off: the bf16 plane on cuBLAS.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.gemm.fp8_o_down", flag, default = false, tune = search)]
pub struct GemmFp8ODown;

/// The most routes a W4A8 select (an MXFP4 bank against e4m3
/// activations) reads its activations back to bf16 for and runs on the
/// e2m1-convert register-dequant kernel (`kernel.moe.mxfp4_cvt`), from
/// `kernel.moe.mxfp4_a8_from`; wider ones, and all where 0, keep the
/// grouped tcgen05 GEMM.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.mxfp4_a8_until", constant(range(0..=65_536)), default = 0, tune = search)]
pub struct MoeMxfp4A8Until(pub u32);

/// The fewest routes a W4A8 select runs on the e2m1-convert
/// register-dequant kernel (up to `kernel.moe.mxfp4_a8_until`); fewer keep
/// the grouped tcgen05 GEMM. Apart from the bf16-activation selects'
/// `kernel.moe.mxfp4_mma_from`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.mxfp4_a8_from", constant(range(0..=65_536)), default = 0, tune = search)]
pub struct MoeMxfp4A8From(pub u32);

/// The fewest routes a W4A8 select runs, where there are no tcgen05 GEMMs,
/// on a block-FP8 copy of its MXFP4 bank widened at load, W8A8 on the FP8
/// MMA (as SGLang reads MXFP4 experts there). 0: never, and no copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.mxfp4_fp8_from", constant(range(0..=65_536)), default = 0, tune = search)]
pub struct MoeMxfp4Fp8From(pub u32);

/// The fewest routes a bf16-activation MXFP4 select runs, on Hopper, on a
/// bf16 copy of its bank widened once at load (each value exactly), on the
/// warp-specialized wgmma GEMM. 0: never, and no copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.mxfp4_bf16_from", constant(range(0..=65_536)), default = 0, tune = search)]
pub struct MoeMxfp4Bf16From(pub u32);

/// The fewest routes a block-FP8 select quantizes its rows for and runs on
/// the FP8 MMA (W8A8); fewer keep the register-held W8A16 kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.fp8a8_from", constant(range(1..=65_536)), default = 64, tune = search)]
pub struct MoeFp8a8From(pub u32);

/// The fewest routes an expert, on average, a block-FP8 select runs on
/// Hopper's warp-specialized wgmma GEMM (128 routes by 128 weight rows a CTA,
/// a producer warpgroup and two consumers); fewer keep the one-warpgroup
/// select. 0: never.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.fp8a8_ws_from", constant(range(0..=65_536)), default = 0, tune = search)]
pub struct MoeFp8a8WsFrom(pub u32);

/// Whether the warp-specialized block-FP8 select keeps 128 weight rows a
/// CTA where N would take 256 (`kernel.moe.fp8a8_ws_from`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.fp8a8_ws_narrow", flag, default = false, tune = search)]
pub struct MoeFp8a8WsNarrow;

/// The one-warpgroup block-FP8 select (a decode's few routes an expert)
/// with its weight rows landed by TMA, on a bank the device holds. Off but
/// where a chip's profile says.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.fp8a8_wgtma", flag, default = false, tune = search)]
pub struct MoeFp8a8Wgtma;

/// The warp-specialized block-FP8 select (where N takes 256) persistent, its
/// weight rows landed by TMA (`kernel.moe.fp8a8_ws_from`). Off but where a
/// chip's profile says.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.fp8a8_tma", flag, default = false, tune = search)]
pub struct MoeFp8a8Tma;

/// A decode's W8A16 block-FP8 select (`moe_select_fp8_mma`): the CTAs' warps
/// an SM its K split aims at, and the chunks a warp keeps in flight.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.fp8_mma_fill", constant(range(1..=16)), default = 4, tune = search)]
pub struct MoeFp8MmaFill(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.fp8_mma_depth", constant(range(2..=8)), default = 4, tune = search)]
pub struct MoeFp8MmaDepth(pub u32);

/// Whether a routed MLP's down bank keeps the bf16 copy too
/// (`kernel.moe.mxfp4_bf16_from`), not its gate-up bank alone: the copy is
/// four times the bank's bytes, and the cache rows lose what it takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.mxfp4_bf16_down", flag, default = false, tune = search)]
pub struct MoeMxfp4Bf16Down;

/// The percent of the device memory free before the bf16 copies
/// (`kernel.moe.mxfp4_bf16_from`) that they leave free, no bank copied where
/// all of them would take more: the cache rows keep that much. 0: no floor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.mxfp4_bf16_keep", constant(range(0..=100)), default = 0, tune = search)]
pub struct MoeMxfp4Bf16Keep(pub u32);

/// The fewest routes an MXFP4 select runs W4A8 on sm_120a's block-scaled
/// mma.sync, its rows quantized as MXFP8 (as SGLang reads MXFP4 experts on
/// the consumer Blackwells). 0: never.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.mxfp4_w4a8_from", constant(range(0..=65_536)), default = 0, tune = search)]
pub struct MoeMxfp4W4a8From(pub u32);

/// The fewest routes an expert averages that Hopper's NVFP4 selects take the
/// wide wgmma slice at (`moe_select_fp4_wgmma`, two warpgroups on a
/// 128-route slice), as the MXFP4 ones do from 128; fewer, and all where 0,
/// keep the one-warpgroup 64-route slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.nvfp4_wide_from", constant(range(0..=65_536)), default = 0, tune = search)]
pub struct MoeNvfp4WideFrom(pub u32);

/// The fewest routes an NVFP4 select of a W4A4 release runs W4A4 on sm_120a's
/// block-scaled mma.sync, its rows quantized as NVFP4 (as the FlashInfer SM120
/// CUTLASS MoE reads NVFP4 experts on the consumer Blackwells). 0: never.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.nvfp4_w4a4_from", constant(range(0..=65_536)), default = 0, tune = search)]
pub struct MoeNvfp4W4a4From(pub u32);

/// The fewest routes an expert averages that a bf16 select's prefill fire
/// takes on the wide 128 x 256 tile (`moe_select_bf16_gemm_wide`); fewer
/// keep the three-stage 64-route one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.bf16_wide_from", constant(range(1..=65_536)), default = 128, tune = search)]
pub struct MoeBf16WideFrom(pub u32);

/// The stages of the 64-route bf16 select GEMM (`moe_select_bf16_gemm`): three
/// take 72 KiB a CTA, one CTA on a card of 100 KiB an SM; two seat two CTAs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.bf16_gemm_stages", constant(range(2..=4)), default = 3, tune = search)]
pub struct MoeBf16GemmStages(pub u32);

/// The W4A8 select's stages landed by TMA, its rows quantized in route order
/// so an expert's slice is one box. Off but where a chip's profile says.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.mxfp4_w4a8_tma", flag, default = false, tune = search)]
pub struct MoeMxfp4W4a8Tma;

/// The TMA W4A8 select warp-specialized and persistent: a producer
/// warpgroup's lane landing the stages, two MMA warpgroups of 64x64 warps
/// reading them by ldmatrix. Off but where a chip's profile says.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.mxfp4_w4a8_ws", flag, default = false, tune = search)]
pub struct MoeMxfp4W4a8Ws;

/// The fewest rows a projection cut into two row halves (Qwen3.5's qkv|z)
/// lands as two GEMMs off the weight's two slices, where
/// `kernel.elemwise.rows_vec` is on; fewer run the GEMM and the cut.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.gemm.split_rows_from", constant(range(1..=65_536)), default = 256, tune = search)]
pub struct GemmSplitRowsFrom(pub u32);

/// The most rows DeepSeek-V4's attention (the window, the compressed rows,
/// their fold and the sinks) lands in one launch at; more run the four
/// launches. 0 (never) but where a chip's profile says.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.sdpa.compressed_decode_until", constant(range(0..=65_536)), default = 0, tune = search)]
pub struct CompressedDecodeUntil(pub u32);

/// Whether a selected (sparse) attention runs on the tensor cores, a block a
/// row and kv head, rather than the scalar walk. Off reads every key the
/// scalar way.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.sdpa.selected_mma", flag, default = false, tune = search)]
pub struct SdpaSelectedMma;

/// The most blocks a cluster splits a tensor-core selected walk's (row, kv
/// head) across, halved while the fire's clustered blocks would fill more
/// than a quarter of the SMs (a decode's lone row takes the most), each block
/// eight warps on a slice of the key chunks, the slices folded through
/// distributed shared memory; 0 keeps one block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.sdpa.selected_cluster", constant(set(0, 2, 4, 8)), default = 0, tune = search)]
pub struct SdpaSelectedCluster(pub u32);

/// Whether a compressed-pool attention (`attention.pool_lse`, and its
/// selected form) runs on the tensor cores, a block a row's 16 heads, rather
/// than the scalar walk a block a row and head. Off reads the pool the
/// scalar way.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.sdpa.pool_mma", flag, default = false, tune = search)]
pub struct SdpaPoolMma;

/// The fewest rows DeepSeek-V4's attention (`attention.pool_attention`: the
/// window, the pool, their merge and the sinks) runs as one tcgen05 pass,
/// a block a row (`attn/compressed/sparse_sm100.cuh`, sm_100a: Q in TMEM, whole 64-key
/// tiles, V the tile K brought) rather than its four ops. 0 never does.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.sdpa.compressed_prefill_from", constant(range(0..=1_048_576)), default = 0, tune = search)]
pub struct SdpaCompressedPrefillFrom(pub u32);

/// Whether DeepSeek-V4.1's Causal Encoder-Decoder prefills by bounded
/// replay, as its release describes: a long prompt's leading rows run the
/// encoder alone (and the decoder's sources, its pool and index keys), the
/// decoder replaying only the prompt's last window, its windows held above
/// each sequence's replay floor (`attention.pool_attention` always on the
/// fused kernels, which read the floor). Off runs every row through every
/// layer, as vLLM does. It changes what the model computes, so no search
/// turns it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.sdpa.compressed_replay", flag, default = false, tune = never)]
pub struct SdpaCompressedReplay;

/// The fewest rows DeepSeek-V4.1's attention over its FP4 cache (an MXFP8
/// window over NVFP4 entries) takes the tcgen05 pass a block a row, which
/// widens each row's keys once for all 64 heads as its tiles land, rather
/// than the decode launch, whose four blocks a row widen them each. 0 never
/// does below `kernel.sdpa.compressed_prefill_from`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.sdpa.compressed_fp4_pass_from", constant(range(0..=1_048_576)), default = 0, tune = search)]
pub struct SdpaCompressedFp4PassFrom(pub u32);

/// The most rows a grouped projection on an fp8 plane (`kernel.gemm.fp8_o_down`)
/// runs group by group on the tcgen05 GEMM against the plane as it is, past
/// the mma.sync kernel's eight; more widen the plane to bf16 for cuBLAS's
/// strided batch. 0 always widens.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.gemm.fp8_grouped_tc5_until", constant(range(0..=1_048_576)), default = 0, tune = search)]
pub struct GemmFp8GroupedTc5Until(pub u32);

/// Whether a sparse MLA's selected attention (64 absorbed heads over a
/// 512-wide bf16 latent and a 64-wide rotated part or none: GLM-5.3's and
/// GLM-5.3-Flash's DSA) runs a block a row on tcgen05
/// (`attn/mla_sparse.cuh`, sm_100a); off, the warp-a-key form serves it as
/// before.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.sdpa.mla_sparse", flag, default = false, tune = search)]
pub struct SdpaMlaSparse;

/// Whether the paged latent attention (64 heads in whole groups over a
/// 512-wide bf16 latent and a 64-wide rotated part: GLM-5.3's DSA) runs 64
/// heads a CTA on Hopper's wgmma (`attn/mla/sparse_sm90.cu`); off, the
/// 16-head mma.sync kernel serves it as before.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.sdpa.mla_wgmma", flag, default = false, tune = search)]
pub struct SdpaMlaWgmma;

/// The fewest rows a latent attention fire runs the wgmma kernel at
/// (`kernel.sdpa.mla_wgmma`); fewer (a decode's few rows) keep the 16-head
/// kernel, whose keys split wider.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.sdpa.mla_wgmma_rows", constant(range(1..=65_536)), default = 1, tune = search)]
pub struct SdpaMlaWgmmaRows(pub u32);

/// Whether the tcgen05 sparse MLA pass reads a row that sees no more keys
/// than its selection holds (a decode at a short context, a prefill's rows
/// before the top-k) as dense: every key it sees in order, its selection
/// unread, as its index (which ranks all of them) selected. Off reads every
/// row's selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.sdpa.mla_dense_short", flag, default = false, tune = search)]
pub struct SdpaMlaDenseShort;

/// Whether a pooled index (`attention.index_topk`) scores its blocks on the
/// tensor cores rather than a thread a block. Off scores the scalar way.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.sdpa.index_mma", flag, default = false, tune = search)]
pub struct SdpaIndexMma;

/// Whether a prefill's pooled index (512 rows and up, 64 heads of 128)
/// scores on tcgen05 (`attn/index_tc5.cuh`: two rows' heads an MMA's 128
/// lanes against tiles of 128 blocks), then ranks in a launch of its own;
/// off, the mma.sync scorer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.sdpa.index_tc5", flag, default = false, tune = search)]
pub struct SdpaIndexTc5;

/// Whether a pooled index over FP4 keys (DeepSeek-V4.1's, its queries read
/// at FP4) scores them on tcgen05's block-scaled MMA as they are
/// (`attn/index/logits_fp4_sm100.cu`: e2m1 against e2m1, a key a lane, a
/// decode's keys split over the multiprocessors), then ranks in a launch of
/// its own; off, the keys are widened to bf16 for the other scorers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.sdpa.index_fp4_tc5", flag, default = false, tune = search)]
pub struct SdpaIndexFp4Tc5;

/// Whether a prefill's hyper-connection pre-mix norm lands its row's e4m3
/// 1x128 operand beside it, for the fp8 GEMMs that read it next, in place of
/// their quantize launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.elemwise.norm_emit", flag, default = false, tune = search)]
pub struct ElemwiseNormEmit;

/// Whether a pooled index (`attention.index_topk`) finds its best blocks by
/// a radix select (four histogram passes, then a block scan) rather than
/// forty bisection passes and a one-thread walk. Off bisects.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.sdpa.index_radix", flag, default = false, tune = search)]
pub struct SdpaIndexRadix;

/// The most rows a scored index's radix ranking spreads each row's keys
/// over a group of CTAs for (`attn/index/select.cu`, arch-generic), its
/// picks the block-a-row ranking's; more rows rank a block a row. 0 never.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.sdpa.index_split_until", constant(range(0..=65_536)), default = 256, tune = search)]
pub struct SdpaIndexSplitUntil(pub u32);

/// The widest dense bf16 product (in columns) the GEMM tuner may also time
/// on the narrow kernel (a block a row, every column's sum in registers);
/// 0 never offers it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.gemm.narrow_n", constant(range(0..=8)), default = 0, tune = search)]
pub struct GemmNarrowN(pub u32);

/// How a bf16 GEMV (one activation row) is laid out: `wide` (an 8-warp
/// split-K block up to `kernel.gemv.splitk_max_n` columns, 4 rows x 4 warps
/// past it), or `narrow` (4 warps x 2 for both), which Blackwell prefers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.gemv.bf16", default = "wide", tune = search)]
pub enum GemvBf16 {
    Wide,
    Narrow,
}

/// The widest bf16 GEMV that splits its contraction across warps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.gemv.splitk_max_n", constant(range(0..=1_048_576)), default = 4096, tune = search)]
pub struct GemvSplitkMaxN(pub u32);

/// How MLA attention runs: the FA2 kernel at the widest shared-memory arm
/// that fits, or the naive kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.mla.path", default = "fa2", tune = search)]
pub enum MlaPath {
    Fa2,
    Naive,
}

/// The fewest rows a quantised projection takes the tiled GEMM for (and,
/// for a held bank, the bf16 decode into cuBLAS); fewer take the GEMV.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.qmm.gemm_from", constant(range(1..=4096)), default = 16, tune = search)]
pub struct QmmGemmFrom(pub u32);

/// The rows from which a tiled four-bit decode point multiplies on the
/// tensor cores (`gemv_affine_tiled_mma`); below, on the CUDA cores.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.qmm.gemv_mma_from", constant(range(1..=17)), default = 2, tune = search)]
pub struct QmmGemvMmaFrom(pub u32);

/// The fewest rows the tiled quantised GEMM takes its long tile (64 x 128,
/// 2 stages) for; fewer take the short one (32 x 128, 4 stages).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.qmm.long_rows", constant(range(1..=65_536)), default = 512, tune = search)]
pub struct QmmLongRows(pub u32);

/// Warps a split-K tiled GEMM aims to put on each SM.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.qmm.split_warps_per_sm", constant(range(1..=1024)), default = 58, tune = search)]
pub struct QmmSplitWarpsPerSm(pub u32);

/// The deepest split-K for 8 rows or fewer, and for more.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.qmm.split_thin_max", constant(set(8, 16, 32)), default = 32, tune = search)]
pub struct QmmSplitThinMax(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.qmm.split_wide_max", constant(set(8, 16, 32)), default = 16, tune = search)]
pub struct QmmSplitWideMax(pub u32);

/// Prefill attention CTAs per SM: the grid a split prefill fills, and the
/// floor a recorded prefill pads its tiles to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.sdpa.prefill.ctas_per_sm", constant(range(1..=8)), default = 2, tune = search)]
pub struct PrefillCtasPerSm(pub u32);

/// The cuBLASLt workspace, in MiB: more unlocks split-K and stream-K
/// algorithms.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.gemm.workspace_mb", constant(set(4, 8, 16, 32, 64)), default = 8, tune = search)]
pub struct GemmWorkspaceMb(pub u32);

/// How many cuBLASLt heuristic candidates a dense GEMM shape is timed over.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.gemm.heuristics", constant(range(1..=32)), default = 8, tune = search)]
pub struct GemmHeuristics(pub u32);

/// The most rows the skinny bf16 skeleton serves: the most an anchored
/// region fires it at, and the most a dense bf16 product may time it for
/// beside cuBLAS's algorithms. Its tile holds 64; 0 never takes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.gemm.skinny_rows", constant(range(0..=64)), default = 64, tune = search)]
pub struct GemmSkinnyRows(pub u32);

/// Routes per expert above which mxfp4 routed matmuls group: the grouped
/// kernels read an expert once per batch, the by-route one once per route
/// at the card's streaming rate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.mxfp4_grouped_reuse", constant(range(0..=64)), default = 2, tune = search)]
pub struct MoeMxfp4GroupedReuse(pub u32);

/// Whether routed matmuls over affine (mlx u4) banks take the grouped
/// kernel once enough routes come, and whether bf16 rows there take tensor
/// cores (WMMA).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.affine_grouped", flag, default = true, tune = search)]
pub struct MoeAffineGrouped;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.affine_wmma", flag, default = true, tune = search)]
pub struct MoeAffineWmma;

/// The fewest routes an affine routed matmul groups at.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.affine_grouped_from", constant(range(1..=65_536)), default = 16, tune = search)]
pub struct MoeAffineGroupedFrom(pub u32);

/// Whether a 128-wide gated delta prefill runs the two-launch tensor-core
/// scan (its scan block holds about 123 KiB of shared memory) rather than
/// the three wmma launches; a card whose blocks cannot opt into that much
/// keeps the three whatever this says.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.ssm.gdn_fused_scan", flag, default = false, tune = search)]
pub struct SsmGdnFusedScan;

/// Whether a 128-wide gated delta prefill runs the one-launch tcgen05 walk
/// (`attn/gdn_tc5.cuh`, sm_100a), the state in TMEM; off, the scan above
/// serves it as before.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.ssm.gdn_tc5", flag, default = false, tune = search)]
pub struct SsmGdnTc5;

/// The fire rows up to which a gated delta fire runs the sequential scan
/// (`ssm_gated_delta_chunked_batched_fla`) over the chunked walk: a verify's
/// or a fold's handful of rows barely fill a chunk, and the scan reads each
/// lane's state once.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.ssm.gdn_scan_until", constant(range(0..=4096)), default = 32, tune = search)]
pub struct SsmGdnScanUntil(pub u32);

/// Whether the row kernels a prefill streams run their bandwidth-shaped
/// forms: a 128- or 256-wide RMS norm a warp a row (per head or whole), a
/// scale-free per-head norm of whole 256-element runs a warp a head, the
/// q/gate cut and sigmoid gate 16 bytes a lane, the rotation of a head's
/// tail four pairs a thread, and DeepSeek-V4's pool gather in one pass over
/// 16-byte runs; off, the block-a-row and element-a-thread forms serve them
/// as before.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.elemwise.rows_vec", flag, default = false, tune = search)]
pub struct ElemwiseRowsVec;

/// Whether the hyper-connection kernels run their tiled and 16-byte forms:
/// the mix projection a block 64 rows of every column over shared-memory
/// tiles, the fold and the gates' pre-mix eight columns a thread, and a
/// scale-free per-head RMS norm a warp a head; off, the forms before them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.elemwise.hc_tile", flag, default = false, tune = search)]
pub struct ElemwiseHcTile;

/// Whether a prefill's hyper-connection mix projection (the stream norm and
/// the projection in one pass) runs on the tensor cores, the f32 weights as
/// two bf16 halves; off, the f32 tile form.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.elemwise.hc_mma", flag, default = false, tune = search)]
pub struct ElemwiseHcMma;

/// The most rows a hyper-connection seam (a sublayer's fold and the next
/// sublayer's whole pre-mix) lands in one tcgen05 launch at
/// (`elemwise/hc_sm100.cu`); more run the fold and the pre-mix apart. 0
/// (never) but where a chip's profile says.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.elemwise.hc_mega_until", constant(range(0..=65_536)), default = 0, tune = search)]
pub struct ElemwiseHcMegaUntil(pub u32);

/// The fewest rows the seam lands in one launch at: below them a decode's
/// fold and pre-mix as their own launches run as fast (their programmatic
/// overlap hides the latencies the seam's split reduction cannot).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.elemwise.hc_mega_from", constant(range(0..=65_536)), default = 0, tune = search)]
pub struct ElemwiseHcMegaFrom(pub u32);

/// Whether the chunked causal conv's 16-byte row-tiled form runs four
/// channels a thread under a 64-register bound (the same sums in the same
/// order); off, eight a thread as before.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.ssm.conv_vec4", flag, default = false, tune = search)]
pub struct SsmConvVec4;

/// Whether a gated delta walk (chunked or a decode step) whose one reader is
/// its gated norm lands its output in bf16 (and the norm reads it so); off,
/// f32, as before.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.ssm.gdn_out_bf16", flag, default = false, tune = search)]
pub struct SsmGdnOutBf16;

/// The most blocks an SM seats of the fused gated delta decode step: 4 but
/// where a chip's profile says (A100's 3: its persistent warps stream the
/// state 7% faster).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.ssm.gdn_step_blocks", constant(set(1, 2, 3, 4)), default = 4, tune = search)]
pub struct SsmGdnStepBlocks(pub u32);

/// Whether the per-route MXFP4 and NVFP4 selects (a decode's few routes an
/// expert, and NVFP4's dense product) run lean: two-warp blocks, one code
/// block a row in flight a lane, the codes widened by integer ops, no
/// converts. Off but where a chip's profile turns it on (A100's).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.moe.mxfp4_select_lean", flag, default = false, tune = search)]
pub struct MoeMxfp4SelectLean;

/// Whether a strided grouped bf16 projection at one row (DeepSeek-V4.1's
/// grouped output LoRA at decode) is one GEMV over every group's rows rather
/// than batched cuBLAS. Off but where a chip's profile turns it on (A100's).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.gemm.grouped_gemv", flag, default = false, tune = search)]
pub struct GemmGroupedGemv;

/// Whether a decode's few rows (`linear::affine::AFFINE_MMA_UNTIL`) of a
/// 4-bit MLX plane run on the mma.sync GEMV (`affine_w4a16_mma`), its codes
/// read once for every row, rather than the per-row affine kernel. Off but
/// where a chip's profile turns it on (A100's).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.gemm.affine_mma", flag, default = false, tune = search)]
pub struct GemmAffineMma;

/// Whether a prefill the tcgen05 FMHA (`attn/tc5_fmha.cuh`, sm_100a) can
/// serve runs on it; off, FA2 serves every prefill, as before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.sdpa.prefill.tc5", flag, default = false, tune = search)]
pub struct PrefillTc5;

/// Whether a 256-wide causal prefill on Hopper (sm_90) runs the wgmma
/// kernel (`attn/prefill_sm90.cu`: 128 packed rows a CTA, scores and values
/// on wgmma); off, FA2 serves it as before.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.sdpa.prefill.sm90", flag, default = false, tune = search)]
pub struct PrefillSm90;

/// The fewest rows a prefill fire runs the Hopper wgmma kernel at
/// (`kernel.sdpa.prefill.sm90`); fewer keep FA2.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.sdpa.prefill.sm90_rows", constant(range(1..=1_048_576)), default = 1, tune = search)]
pub struct PrefillSm90Rows(pub u32);

/// Whether a 256-wide causal prefill on Hopper (sm_90) with no mask plane
/// runs FlashAttention-3's forward kernel (vendored, `vendor/fa3`, linked
/// where the build found nvcc); a step with a mask keeps
/// `kernel.sdpa.prefill.sm90`'s kernel or FA2.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.sdpa.prefill.fa3", flag, default = false, tune = search)]
pub struct PrefillFa3;

/// Whether a sliding 256-wide prefill (Gemma-4's) on the tcgen05 FMHA runs
/// the 128-key-tile kernel (`tc5_fmha_prefill_wide`) rather than the 64-key
/// one; a 256-wide prefill without a window runs it either way.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.sdpa.prefill.wide_sliding", flag, default = false, tune = search)]
pub struct PrefillWideSliding;

/// The fewest query heads to a KV head at which a single-token row reads
/// the cache through the prefill kernel (tensor cores over the group's
/// rows) instead of the decode kernel; 0 never does.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.sdpa.decode.grouped_prefill_from", constant(range(0..=64)), default = 0, tune = search)]
pub struct DecodeGroupedPrefillFrom(pub u32);

/// Whether a wide group's single-token rows that also land their
/// log-sum-exp (gpt-oss's, for its sinks) take the prefill kernel too,
/// where their plan has no sliding window.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.sdpa.decode.grouped_prefill_lse", flag, default = false, tune = search)]
pub struct DecodeGroupedPrefillLse;

/// Whether those log-sum-exp rows take the prefill kernel under a sliding
/// window too (MiMo's sink layers: a wide group the decode kernel walks on
/// CUDA cores).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.sdpa.decode.grouped_prefill_window", flag, default = false, tune = search)]
pub struct DecodeGroupedPrefillWindow;

/// Whether the FA2 prefill kernel (a decode's grouped rows too) reads a
/// pool's live widths out of its wider heads (MiMo's 192-wide keys and
/// 128-wide values stored 256 wide), not the padding. Off but where a chip's
/// profile turns it on (A100's).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.sdpa.fa2_live", flag, default = false, tune = search)]
pub struct Fa2Live;

/// Whether a paged decode of a group of at most eight query heads reads its
/// cache on tensor cores (`attn/decode_gqa_sm80.cu`, the group's rows one MMA tile)
/// rather than the FA2 decode kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.sdpa.decode.gqa", flag, default = false, tune = search)]
pub struct DecodeGqa;

/// The fewest query heads a KV head that a paged decode takes the
/// tensor-core kernel at (`kernel.sdpa.decode.gqa`); narrower groups keep
/// the FA2 decode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.sdpa.decode.gqa_min_group", constant(range(1..=8)), default = 1, tune = search)]
pub struct DecodeGqaMinGroup(pub u32);

/// The fewest requests a 64-wide decode takes the tensor-core kernel at;
/// narrower, the FA2 decode reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.sdpa.decode.gqa_from_64", constant(range(0..=65_536)), default = 0, tune = search)]
pub struct DecodeGqaFrom64(pub u32);

/// The widest sliding window (keys a query row sees) the tensor-core decode
/// reads whole, a block a (request, kv head) landing its rows and sinks
/// itself, with no split to fold; 0 splits every window as the plan sizes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.sdpa.decode.gqa_whole_window", constant(range(0..=65_536)), default = 0, tune = search)]
pub struct DecodeGqaWholeWindow(pub u32);

/// The most blocks a cluster splits an unwindowed tensor-core decode row's
/// keys across, folding them through distributed shared memory in place of
/// the plan's split and its fold launch; 0 leaves the split to the plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.sdpa.decode.gqa_cluster", constant(set(0, 1, 2, 4, 8)), default = 0, tune = search)]
pub struct DecodeGqaCluster(pub u32);

/// Whether a 64-wide tensor-core decode over a bf16 pool keeps three key
/// tiles in flight a warp rather than two, its key rows swizzled rather than
/// padded so four blocks still share an SM: a decode's two or three tiles a
/// warp load at once, one memory latency rather than two. The same products,
/// so the same bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.sdpa.decode.gqa_deep_64", flag, default = false, tune = search)]
pub struct DecodeGqaDeep64;

/// Whether a split attention's partial states fold a warp a (row, head)
/// rather than through the staged persistent merge.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Decision)]
#[decision(id = "kernel.sdpa.merge_warp", flag, default = false, tune = search)]
pub struct SdpaMergeWarp;

pub fn register(registry: &mut Registry) {
    registry
        .add::<MoeMxfp4Grouped>()
        .add::<MoeMxfp4Wmma>()
        .add::<GemvBf16>()
        .add::<GemvSplitkMaxN>()
        .add::<MlaPath>()
        .add::<QmmGemmFrom>()
        .add::<QmmGemvMmaFrom>()
        .add::<QmmLongRows>()
        .add::<QmmSplitWarpsPerSm>()
        .add::<QmmSplitThinMax>()
        .add::<QmmSplitWideMax>()
        .add::<PrefillCtasPerSm>()
        .add::<GemmWorkspaceMb>()
        .add::<GemmHeuristics>()
        .add::<GemmSkinnyRows>()
        .add::<MoeMxfp4GroupedReuse>()
        .add::<MoeAffineGrouped>()
        .add::<MoeAffineWmma>()
        .add::<MoeAffineGroupedFrom>()
        .add::<MoeTc5>()
        .add::<MoeTc5From>()
        .add::<GemmSplitRowsFrom>()
        .add::<CompressedDecodeUntil>()
        .add::<SsmGdnFusedScan>()
        .add::<SsmGdnTc5>()
        .add::<SsmGdnScanUntil>()
        .add::<ElemwiseRowsVec>()
        .add::<ElemwiseHcTile>()
        .add::<ElemwiseHcMma>()
        .add::<ElemwiseHcMegaUntil>()
        .add::<ElemwiseHcMegaFrom>()
        .add::<SsmConvVec4>()
        .add::<SsmGdnOutBf16>()
        .add::<SsmGdnStepBlocks>()
        .add::<MoeMxfp4SelectLean>()
        .add::<GemmGroupedGemv>()
        .add::<GemmAffineMma>()
        .add::<SdpaMergeWarp>()
        .add::<MoeMxfp4MmaUntil>()
        .add::<MoeMxfp4MmaFrom>()
        .add::<MoeMxfp4MmaPerFrom>()
        .add::<MoeMxfp4RunUntil>()
        .add::<MoeMxfp4Cvt>()
        .add::<MoeMxfp4F16>()
        .add::<MoeMxfp4CvtKsplitUntil>()
        .add::<MoeMxfp4StagedNarrowUntil>()
        .add::<MoeMxfp4StagedFrom>()
        .add::<GemmFp8ODown>()
        .add::<MoeMxfp4A8Until>()
        .add::<MoeMxfp4A8From>()
        .add::<MoeMxfp4Fp8From>()
        .add::<MoeMxfp4Bf16From>()
        .add::<MoeMxfp4Bf16Down>()
        .add::<MoeFp8a8From>()
        .add::<MoeFp8a8WsFrom>()
        .add::<MoeFp8a8WsNarrow>()
        .add::<MoeFp8a8Tma>()
        .add::<MoeFp8a8Wgtma>()
        .add::<MoeFp8MmaFill>()
        .add::<MoeFp8MmaDepth>()
        .add::<MoeMxfp4Bf16Keep>()
        .add::<MoeMxfp4W4a8From>()
        .add::<MoeNvfp4W4a4From>()
        .add::<MoeBf16WideFrom>()
        .add::<MoeBf16GemmStages>()
        .add::<MoeNvfp4WideFrom>()
        .add::<MoeMxfp4W4a8Tma>()
        .add::<MoeMxfp4W4a8Ws>()
        .add::<MoeW4a4FusedFrom>()
        .add::<MoeW4a8FusedFrom>()
        .add::<MoeMegaUntil>()
        .add::<MoeMegaBf16From>()
        .add::<MlaExpandedFrom>()
        .add::<GemmFp8GemvUntil>()
        .add::<GemmFp8Shadow>()
        .add::<GemmFp8WideFrom>()
        .add::<GemmFp8Mx>()
        .add::<GemmFp8MmaGemvUntil>()
        .add::<GemmFp8MmaKUntil>()
        .add::<AttnResFusedNorm>()
        .add::<SsmKdaChunked>()
        .add::<MoeW4a4FusedLayout>()
        .add::<MoeEvenWavesFrom>()
        .add::<MoeRoutesSized>()
        .add::<MoeSelectBf16Tma>()
        .add::<MoeGatherAheadUntil>()
        .add::<AttnQkvRowsFrom>()
        .add::<SsmKdaStepFused>()
        .add::<GemmSplitLaunchNs>()
        .add::<GemmSplitLaunchFrom>()
        .add::<GemmTc5Raster>()
        .add::<KernelPdl>()
        .add::<GemmRowsM>()
        .add::<GemmStreamedUntil>()
        .add::<GemmBf16SplitFrom>()
        .add::<GemmTc5SplitTickets>()
        .add::<MoeNvfp4MmaUntil>()
        .add::<MoeGateTc5Until>()
        .add::<MoeNvfp4MmaFrom>()
        .add::<PrefillTc5>()
        .add::<PrefillSm90>()
        .add::<PrefillSm90Rows>()
        .add::<PrefillFa3>()
        .add::<PrefillWideSliding>()
        .add::<DecodeGroupedPrefillFrom>()
        .add::<DecodeGroupedPrefillLse>()
        .add::<DecodeGroupedPrefillWindow>()
        .add::<Fa2Live>()
        .add::<DecodeGqa>()
        .add::<DecodeGqaMinGroup>()
        .add::<DecodeGqaFrom64>()
        .add::<DecodeGqaWholeWindow>()
        .add::<DecodeGqaCluster>()
        .add::<DecodeGqaDeep64>()
        .add::<SdpaSelectedMma>()
        .add::<SdpaSelectedCluster>()
        .add::<SdpaIndexMma>()
        .add::<SdpaIndexTc5>()
        .add::<SdpaIndexFp4Tc5>()
        .add::<ElemwiseNormEmit>()
        .add::<SdpaIndexRadix>()
        .add::<SdpaIndexSplitUntil>()
        .add::<SdpaPoolMma>()
        .add::<SdpaCompressedPrefillFrom>()
        .add::<SdpaCompressedReplay>()
        .add::<SdpaCompressedFp4PassFrom>()
        .add::<GemmFp8GroupedTc5Until>()
        .add::<SdpaMlaSparse>()
        .add::<SdpaMlaWgmma>()
        .add::<SdpaMlaWgmmaRows>()
        .add::<SdpaMlaDenseShort>()
        .add::<GemmNarrowN>();
}

/// [`Tuning`]'s fields, each with its registry default and its read off a
/// profile: `on D` a flag decision, `get D` a constant one's value, `is
/// D::V` whether a choice decision picks `V`. Each field has an accessor of
/// its name that records the decision as read on the profile it came from:
/// a decision counts as read only where a dispatch consults it for the
/// loaded model's shapes, so `pie tune` times it only on models it can move.
macro_rules! tuning {
    ($($(#[$doc:meta])* $field:ident: $ty:ty = $default:expr, $how:ident $($decision:ident)::+;)*) => {
        /// The kernel decisions one load runs under, resolved once from its
        /// profile; dispatch reads them through the accessors, which record
        /// the read (a field read directly records nothing: for tests and
        /// for code that sizes rather than dispatches).
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub struct Tuning {
            $($(#[$doc])* pub $field: $ty,)*
            /// The profile's read flags, one a field: `None` for values
            /// built by hand.
            pub reads: Reads,
            /// The device's roofline, which a kernel with several legs
            /// prices them by: [`Roof::UNSTATED`] for values built by hand.
            pub roof: Roof,
            /// Every row's numbers its own, whatever shares its pass
            /// (`[engine] batch_invariant`, no profile's decision): products
            /// on the tensor cores' order at every row count, attention in
            /// one tile, unsplit.
            pub batch_invariant: bool,
        }

        #[allow(non_camel_case_types)]
        enum Field { $($field,)* }

        impl Tuning {
            /// The registry defaults; a test holds the two equal.
            pub const DEFAULT: Tuning = Tuning { $($field: $default,)* reads: Reads(None), roof: Roof::UNSTATED, batch_invariant: false };

            /// `profile`'s values, unread until a dispatch consults one.
            #[must_use]
            pub fn of(profile: &Profile) -> Tuning {
                let marks = vec![$(tuning!(@mark profile, $how $($decision)::+),)*];
                Tuning {
                    $($field: tuning!(@peek profile, $how $($decision)::+),)*
                    reads: Reads(Some(Box::leak(marks.into_boxed_slice()))),
                    roof: Roof::of(&profile.rates()),
                    batch_invariant: false,
                }
            }

            $(
                #[doc = concat!("`", stringify!($field), "`, recorded as read.")]
                #[must_use]
                #[inline]
                pub fn $field(&self) -> $ty {
                    self.reads.raise(Field::$field as usize);
                    self.$field
                }
            )*
        }
    };
    (@peek $p:ident, on $d:ident) => { $p.peek::<$d>().is_some() };
    (@peek $p:ident, get $d:ident) => { $p.peek::<$d>().expect("a constant is total").0 };
    (@peek $p:ident, is $d:ident :: $v:ident) => {
        *$p.peek::<$d>().expect("a choice is total") == $d::$v
    };
    (@mark $p:ident, $how:ident $d:ident $(:: $v:ident)?) => { $p.mark::<$d>() };
}

/// Where a [`Tuning`]'s reads land: its profile's read flags, one a field,
/// held for the life of the process (a load's tuning is copied onto every
/// stream it opens). Equal whatever it holds: two tunings with the same
/// values are the same tuning.
#[derive(Clone, Copy, Default)]
pub struct Reads(Option<&'static [profile::Mark]>);

impl Reads {
    #[inline]
    fn raise(self, field: usize) {
        if let Some(marks) = self.0 {
            marks[field].raise();
        }
    }
}

impl PartialEq for Reads {
    fn eq(&self, _: &Reads) -> bool {
        true
    }
}

impl Eq for Reads {}

/// The roofline a kernel prices its legs by: what a dependent launch adds,
/// device memory's bytes a ns, and the matmul's flops a ns by rows at each
/// square width. A load's are its profile's `[rates]`, every one stated
/// before it fires (`engine::rates::rates_at_load`). Each distinct set is
/// kept once for the process (a load's tuning is copied onto every stream it
/// opens, and `pie tune` builds one a candidate).
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct Roof(Option<&'static RoofRates>);

/// What a [`Roof`] states.
#[derive(Debug, PartialEq)]
pub struct RoofRates {
    pub launch_ns: f64,
    pub bytes_per_ns: f64,
    /// Matmul flops a ns by rows at each square width, ascending in width.
    pub gemm_by_rows: Vec<(u32, Vec<(u32, f64)>)>,
}

impl Eq for RoofRates {}

impl RoofRates {
    /// The matmul's flops a ns at `m` rows of an `n x k` plane.
    #[must_use]
    pub fn gemm_rate(&self, m: u32, n: u32, k: u32) -> f64 {
        profile::curves::gemm_rate(&self.gemm_by_rows, m, n, k)
    }
}

impl Roof {
    /// No rates: a tuning built by hand.
    pub const UNSTATED: Roof = Roof(None);

    /// `rates`' roofline, [`Roof::UNSTATED`] where it lacks the launch, the
    /// bandwidth or the matmul curves.
    #[must_use]
    pub fn of(rates: &profile::rates::Rates) -> Roof {
        let (Some(launch_ns), Some(gbps), Some(curves)) = (
            rates.launch_ns,
            rates.hbm_gbps,
            rates.gemm_tflops_by_rows.as_ref(),
        ) else {
            return Roof::UNSTATED;
        };
        let flops = |c: &Vec<(u32, f64)>| c.iter().map(|&(m, t)| (m, t * 1e3)).collect();
        Roof::stated(RoofRates {
            launch_ns: launch_ns as f64,
            bytes_per_ns: gbps,
            gemm_by_rows: curves.iter().map(|(w, c)| (*w, flops(c))).collect(),
        })
    }

    /// `rates` as a roofline.
    #[must_use]
    pub fn stated(rates: RoofRates) -> Roof {
        static KEPT: std::sync::Mutex<Vec<&'static RoofRates>> = std::sync::Mutex::new(Vec::new());
        let mut kept = KEPT.lock().expect("roof lock poisoned");
        if let Some(&have) = kept.iter().find(|&&have| *have == rates) {
            return Roof(Some(have));
        }
        let have: &'static RoofRates = Box::leak(Box::new(rates));
        kept.push(have);
        Roof(Some(have))
    }

    /// The rates, `None` for [`Roof::UNSTATED`].
    #[must_use]
    pub const fn rates(self) -> Option<&'static RoofRates> {
        self.0
    }
}

impl std::fmt::Debug for Roof {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0 {
            Some(rates) => write!(f, "Roof({rates:?})"),
            None => f.write_str("Roof(unstated)"),
        }
    }
}

impl std::fmt::Debug for Reads {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(if self.0.is_some() {
            "Reads(profile)"
        } else {
            "Reads(none)"
        })
    }
}

tuning! {
    mxfp4_grouped: bool = true, on MoeMxfp4Grouped;
    mxfp4_wmma: bool = true, on MoeMxfp4Wmma;
    /// `kernel.gemv.bf16 = narrow`.
    gemv_narrow: bool = false, is GemvBf16::Narrow;
    gemv_splitk_max_n: u32 = 4096, get GemvSplitkMaxN;
    /// `kernel.mla.path = naive`.
    mla_naive: bool = false, is MlaPath::Naive;
    qmm_gemm_from: u32 = 16, get QmmGemmFrom;
    qmm_gemv_mma_from: u32 = 2, get QmmGemvMmaFrom;
    qmm_long_rows: u32 = 512, get QmmLongRows;
    qmm_split_warps_per_sm: u32 = 58, get QmmSplitWarpsPerSm;
    qmm_split_thin_max: u32 = 32, get QmmSplitThinMax;
    qmm_split_wide_max: u32 = 16, get QmmSplitWideMax;
    prefill_ctas_per_sm: u32 = 2, get PrefillCtasPerSm;
    gemm_workspace_mb: u32 = 8, get GemmWorkspaceMb;
    gemm_heuristics: u32 = 8, get GemmHeuristics;
    gemm_skinny_rows: u32 = 64, get GemmSkinnyRows;
    mxfp4_grouped_reuse: u32 = 2, get MoeMxfp4GroupedReuse;
    affine_grouped: bool = true, on MoeAffineGrouped;
    affine_wmma: bool = true, on MoeAffineWmma;
    affine_grouped_from: u32 = 16, get MoeAffineGroupedFrom;
    moe_tc5: bool = false, on MoeTc5;
    moe_tc5_from: u32 = 16, get MoeTc5From;
    gemm_split_rows_from: u32 = 256, get GemmSplitRowsFrom;
    compressed_decode_until: u32 = 0, get CompressedDecodeUntil;
    ssm_gdn_fused_scan: bool = false, on SsmGdnFusedScan;
    ssm_gdn_tc5: bool = false, on SsmGdnTc5;
    ssm_gdn_scan_until: u32 = 32, get SsmGdnScanUntil;
    rows_vec: bool = false, on ElemwiseRowsVec;
    hc_tile: bool = false, on ElemwiseHcTile;
    hc_mma: bool = false, on ElemwiseHcMma;
    hc_mega_until: u32 = 0, get ElemwiseHcMegaUntil;
    hc_mega_from: u32 = 0, get ElemwiseHcMegaFrom;
    ssm_conv_vec4: bool = false, on SsmConvVec4;
    ssm_gdn_out_bf16: bool = false, on SsmGdnOutBf16;
    ssm_gdn_step_blocks: u32 = 4, get SsmGdnStepBlocks;
    mxfp4_select_lean: bool = false, on MoeMxfp4SelectLean;
    grouped_gemv: bool = false, on GemmGroupedGemv;
    affine_mma: bool = false, on GemmAffineMma;
    merge_warp: bool = false, on SdpaMergeWarp;
    mxfp4_mma_until: u32 = 0, get MoeMxfp4MmaUntil;
    mxfp4_mma_from: u32 = 64, get MoeMxfp4MmaFrom;
    mxfp4_mma_per_from: u32 = 0, get MoeMxfp4MmaPerFrom;
    mxfp4_run_until: u32 = 16, get MoeMxfp4RunUntil;
    mxfp4_cvt: bool = false, on MoeMxfp4Cvt;
    moe_mxfp4_f16: bool = false, on MoeMxfp4F16;
    mxfp4_cvt_ksplit_until: u32 = 0, get MoeMxfp4CvtKsplitUntil;
    mxfp4_staged_narrow_until: u32 = 0, get MoeMxfp4StagedNarrowUntil;
    mxfp4_staged_from: u32 = 16, get MoeMxfp4StagedFrom;
    fp8_o_down: bool = false, on GemmFp8ODown;
    mxfp4_a8_until: u32 = 0, get MoeMxfp4A8Until;
    mxfp4_a8_from: u32 = 0, get MoeMxfp4A8From;
    mxfp4_fp8_from: u32 = 0, get MoeMxfp4Fp8From;
    mxfp4_bf16_from: u32 = 0, get MoeMxfp4Bf16From;
    mxfp4_bf16_down: bool = false, on MoeMxfp4Bf16Down;
    fp8a8_from: u32 = 64, get MoeFp8a8From;
    fp8a8_ws_from: u32 = 0, get MoeFp8a8WsFrom;
    fp8a8_ws_narrow: bool = false, on MoeFp8a8WsNarrow;
    fp8a8_tma: bool = false, on MoeFp8a8Tma;
    fp8a8_wgtma: bool = false, on MoeFp8a8Wgtma;
    fp8_mma_fill: u32 = 4, get MoeFp8MmaFill;
    fp8_mma_depth: u32 = 4, get MoeFp8MmaDepth;
    mxfp4_bf16_keep: u32 = 0, get MoeMxfp4Bf16Keep;
    mxfp4_w4a8_from: u32 = 0, get MoeMxfp4W4a8From;
    nvfp4_w4a4_from: u32 = 0, get MoeNvfp4W4a4From;
    bf16_wide_from: u32 = 128, get MoeBf16WideFrom;
    bf16_gemm_stages: u32 = 3, get MoeBf16GemmStages;
    nvfp4_wide_from: u32 = 0, get MoeNvfp4WideFrom;
    mxfp4_w4a8_tma: bool = false, on MoeMxfp4W4a8Tma;
    mxfp4_w4a8_ws: bool = false, on MoeMxfp4W4a8Ws;
    moe_w4a4_fused_from: u32 = 65_536, get MoeW4a4FusedFrom;
    moe_w4a8_fused_from: u32 = 65_536, get MoeW4a8FusedFrom;
    moe_mega_until: u32 = 0, get MoeMegaUntil;
    moe_mega_bf16_from: u32 = 0, get MoeMegaBf16From;
    mla_expanded_from: u32 = 65_536, get MlaExpandedFrom;
    gemm_fp8_gemv_until: u32 = 0, get GemmFp8GemvUntil;
    gemm_fp8_shadow: bool = false, on GemmFp8Shadow;
    gemm_fp8_wide_from: u32 = 0, get GemmFp8WideFrom;
    gemm_fp8_mx: bool = false, on GemmFp8Mx;
    gemm_fp8_mma_gemv_until: u32 = 0, get GemmFp8MmaGemvUntil;
    gemm_fp8_mma_k_until: u32 = 0, get GemmFp8MmaKUntil;
    attn_res_fused_norm: bool = false, on AttnResFusedNorm;
    ssm_kda_chunked: bool = false, on SsmKdaChunked;
    moe_w4a4_fused_layout: bool = false, on MoeW4a4FusedLayout;
    moe_even_waves_from: u32 = 0, get MoeEvenWavesFrom;
    moe_routes_sized: bool = false, on MoeRoutesSized;
    moe_select_bf16_tma: bool = true, on MoeSelectBf16Tma;
    moe_gather_ahead_until: u32 = 0, get MoeGatherAheadUntil;
    qkv_rows_from: u32 = 64, get AttnQkvRowsFrom;
    ssm_kda_step_fused: bool = false, on SsmKdaStepFused;
    gemm_split_launch_ns: u32 = 0, get GemmSplitLaunchNs;
    gemm_split_launch_from: u32 = 0, get GemmSplitLaunchFrom;
    gemm_tc5_raster: u32 = 8, get GemmTc5Raster;
    pdl: bool = false, on KernelPdl;
    gemm_rows_m: u32 = 0, get GemmRowsM;
    gemm_streamed_until: u32 = 16, get GemmStreamedUntil;
    gemm_bf16_split_from: u32 = 0, get GemmBf16SplitFrom;
    gemm_tc5_split_tickets: u32 = 0, get GemmTc5SplitTickets;
    nvfp4_mma_from: u32 = 1, get MoeNvfp4MmaFrom;
    nvfp4_mma_until: u32 = 0, get MoeNvfp4MmaUntil;
    gate_tc5_until: u32 = 0, get MoeGateTc5Until;
    prefill_tc5: bool = false, on PrefillTc5;
    prefill_sm90: bool = false, on PrefillSm90;
    prefill_sm90_rows: u32 = 1, get PrefillSm90Rows;
    prefill_fa3: bool = false, on PrefillFa3;
    prefill_wide_sliding: bool = false, on PrefillWideSliding;
    decode_grouped_prefill_from: u32 = 0, get DecodeGroupedPrefillFrom;
    decode_grouped_prefill_lse: bool = false, on DecodeGroupedPrefillLse;
    decode_grouped_prefill_window: bool = false, on DecodeGroupedPrefillWindow;
    fa2_live: bool = false, on Fa2Live;
    decode_gqa: bool = false, on DecodeGqa;
    decode_gqa_min_group: u32 = 1, get DecodeGqaMinGroup;
    decode_gqa_from_64: u32 = 0, get DecodeGqaFrom64;
    decode_gqa_whole_window: u32 = 0, get DecodeGqaWholeWindow;
    decode_gqa_cluster: u32 = 0, get DecodeGqaCluster;
    decode_gqa_deep_64: bool = false, on DecodeGqaDeep64;
    selected_mma: bool = false, on SdpaSelectedMma;
    selected_cluster: u32 = 0, get SdpaSelectedCluster;
    index_mma: bool = false, on SdpaIndexMma;
    index_tc5: bool = false, on SdpaIndexTc5;
    index_fp4_tc5: bool = false, on SdpaIndexFp4Tc5;
    norm_emit: bool = false, on ElemwiseNormEmit;
    index_radix: bool = false, on SdpaIndexRadix;
    index_split_until: u32 = 256, get SdpaIndexSplitUntil;
    pool_mma: bool = false, on SdpaPoolMma;
    compressed_prefill_from: u32 = 0, get SdpaCompressedPrefillFrom;
    compressed_replay: bool = false, on SdpaCompressedReplay;
    compressed_fp4_pass_from: u32 = 0, get SdpaCompressedFp4PassFrom;
    gemm_fp8_grouped_tc5_until: u32 = 0, get GemmFp8GroupedTc5Until;
    mla_sparse: bool = false, on SdpaMlaSparse;
    mla_wgmma: bool = false, on SdpaMlaWgmma;
    mla_wgmma_rows: u32 = 1, get SdpaMlaWgmmaRows;
    mla_dense_short: bool = false, on SdpaMlaDenseShort;
    gemm_narrow_n: u32 = 0, get GemmNarrowN;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_tuning_is_the_registry_defaults() {
        let mut r = Registry::new("cuda", &[], &["rows"]);
        register(&mut r);
        assert_eq!(Tuning::of(&r.defaults()), Tuning::DEFAULT);
    }
}
