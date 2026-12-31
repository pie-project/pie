//! Host-only: fallback launcher and helpers for FP8 MoE/grouped selects
//! (grouped BF16/FP8 owned on CUDA by `kernels/cuda/linear/linear.poem` for `linear.matmul_grouped`).

#![allow(unsafe_code)]
#[cfg(feature = "cuda")]
use super::*;
#[cfg(feature = "cuda")]
use crate::kernels_cuda::error::Error;
#[cfg(feature = "cuda")]
use crate::kernels_cuda::jit::{Arg, ArgValue, Ctx, Fire, Launch, kernel, nonzero, refuse, stated};
#[cfg(feature = "cuda")]
use crate::kernels_cuda::tensor::Tensor;
#[cfg(feature = "cuda")]
use dtype::Dtype;

/// Whether this device has the FP8 MMA the W8A8 kernels run on (sm_89 on):
/// where it has no tcgen05, a block-FP8 deployment's batches quantize their
/// rows as the deployment says rather than read them bf16 (`w8a16`).
#[cfg(feature = "cuda")]
#[must_use]
pub fn fp8_w8a8_capable() -> bool {
    crate::kernels_cuda::jit::cache::arch()
        .and_then(|a| {
            a.trim_start_matches("sm_")
                .trim_end_matches(char::is_alphabetic)
                .parse::<u32>()
                .ok()
        })
        .is_some_and(|cc| cc >= 89)
}

pub const FP8_W8A8_DENSE: core::ops::RangeInclusive<u32> = 33..=256;

/// The span a TMA map over a bank's `rows` rows of `row_bytes` takes: the
/// bank at `bank`, or under a table its window, in whole rows.
#[cfg(feature = "cuda")]
pub(super) fn map_window(
    op: &'static str,
    table: ExpertTable,
    bank: u64,
    rows: u32,
    row_bytes: u32,
) -> Result<(u64, u32), Error> {
    if !table.tabled() {
        return Ok((bank, rows));
    }
    let (base, bytes) = table.window;
    let rows = u32::try_from(bytes / u64::from(row_bytes.max(1)))
        .ok()
        .filter(|&r| r > 0);
    match rows {
        Some(rows) if base != 0 => Ok((base, rows)),
        _ => Err(refuse(
            op,
            "a TMA-read bank under an expert table needs the table's window, within 2^32 rows",
        )),
    }
}

/// The K-split partials [`matmul_fp8_w8a8`] lays one a stream for a product
/// of `rows` rows (the most it takes, [`FP8_W8A8_DENSE`]), `k` deep and `n`
/// wide, at its most: the eight splits it clamps to, within K's blocks.
pub(crate) const W8A8_PART: &str = "linear.fp8_w8a8_part";

/// The ticket Hopper's TMA select zeroes each fire, its jobs' counter.
pub(crate) const TMA_TICKET: &str = "linear.fp8a8_tma_ticket";

#[must_use]
pub(crate) fn w8a8_part_bytes(rows: u32, n: u32, k: u32) -> u64 {
    let rows = rows.min(*FP8_W8A8_DENSE.end());
    if rows < *FP8_W8A8_DENSE.start() {
        return 0;
    }
    u64::from(8.min(k / 128)) * u64::from(rows) * u64::from(n) * 4
}

/// The slabs [`quantize_rows_e4m3b128`] lays one a stream over `rows` rows
/// `k` deep: the rows' e4m3 codes and a biased exponent a 1x128 block.
#[must_use]
pub(crate) fn w8a8_slabs(rows: u32, k: u32) -> [(&'static str, u64); 2] {
    let (rows, k) = (u64::from(rows), u64::from(k));
    [
        ("linear.fp8_w8a8_x", rows * k),
        ("linear.fp8_w8a8_xe", rows * (k / 128)),
    ]
}

/// The slabs a block-FP8 product of `m` rows, `n` wide and `k` deep lays
/// one a stream past its codes' own on the W8A8 path: its rows quantized
/// ([`w8a8_slabs`]) and its K-split partials ([`w8a8_part_bytes`]).
#[must_use]
pub(crate) fn dense_w8a8_slabs(m: u32, n: u32, k: u32) -> Vec<(&'static str, u64)> {
    (w8a8_slabs(m, k).into_iter())
        .chain(Some((W8A8_PART, w8a8_part_bytes(m, n, k))).filter(|(_, b)| *b > 0))
        .collect()
}

/// The slabs a select on a block-FP8 bank of `rows` rows `k` deep lays: its
/// rows quantized e4m3 first, W8A8, one a stream, and the ticket Hopper's
/// TMA kernel zeroes each fire, one a region.
#[must_use]
pub(crate) fn select_w8a8_slabs(
    rows: u32,
    k: u32,
) -> Vec<(&'static str, u64, crate::dispatch::Laid)> {
    use crate::dispatch::Laid;
    (w8a8_slabs(rows, k).into_iter())
        .map(|(name, bytes)| (name, bytes, Laid::Stream))
        .chain([(TMA_TICKET, 4, Laid::Region)])
        .collect()
}

/// `x`'s rows as e4m3 in 1x128 blocks (codes, a biased exponent a block) in
/// stream scratch, for [`select_fp8_w8a8`] and [`matmul_fp8_w8a8`].
#[cfg(feature = "cuda")]
pub(super) fn quantize_rows_e4m3b128(
    ctx: &Ctx,
    op: &'static str,
    x: Tensor,
) -> Result<(u64, u64), Error> {
    let [(codes, code_bytes), (exps, exp_bytes)] = w8a8_slabs(x.rows, x.width);
    let bytes = |n: u64| usize::try_from(n).map_err(|_| refuse(op, "too many rows"));
    let codes = ctx.scratch_stream(op, codes, bytes(code_bytes)?)? as u64;
    let exps = ctx.scratch_stream(op, exps, bytes(exp_bytes)?)? as u64;
    let lanes = u32::try_from(exp_bytes * 16).map_err(|_| refuse(op, "too many rows"))?;
    ctx.fire(
        op,
        Fire::at(kernel(ACT_QUANT, "::pie::linear::quantize_rows_e4m3b128"))
            .apply(Launch::grid([lanes.div_ceil(128), 1, 1], [128, 1, 1])),
        &[
            x.arg(),
            ArgValue::Ptr(codes),
            ArgValue::Ptr(exps),
            stated(op, x.rows)?.arg(),
            stated(op, x.width)?.arg(),
        ],
    )?;
    Ok((codes, exps))
}

/// Whether the mma.sync fp8 kernels take a product of `x` against a
/// 128x128-block FP8 plane `n` rows wide: bf16 rows, K in whole 512s (as the
/// load lays the exponents), N in whole 128-row blocks.
#[cfg(feature = "cuda")]
#[must_use]
pub fn fp8_w8a8_takes(x: Tensor, n: u32) -> bool {
    x.dtype == Dtype::Bf16 && x.width > 0 && x.width.is_multiple_of(512) && n.is_multiple_of(128)
}

/// Whether [`select_fp8_w8a8`] takes a select of `x` against a bank `n`
/// rows wide: on Hopper its wgmma kernels step K a 128-wide block at a time,
/// so K in whole 128s (an MXFP4 bank's fp8b128 copy lays its exponents so);
/// elsewhere as [`fp8_w8a8_takes`].
#[cfg(feature = "cuda")]
#[must_use]
pub fn fp8_select_takes(x: Tensor, n: u32) -> bool {
    if hopper_wgmma() {
        x.dtype == Dtype::Bf16
            && x.width > 0
            && x.width.is_multiple_of(128)
            && n.is_multiple_of(128)
    } else {
        fp8_w8a8_takes(x, n)
    }
}

/// `y[route] = q(x[route or its token]) . W[routes[route]]^T` for a
/// 128x128-block FP8 bank (W8A8, `q` the rows' e4m3 1x128 quantization) on
/// mma.sync, off tcgen05: the rows quantized once, routes laid out by expert
/// on-device (graph-safe), each expert's codes read once a slice.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn select_fp8_w8a8(
    ctx: &Ctx,
    x: Tensor,
    codes: u64,
    atoms: u64,
    experts: u32,
    routes: Tensor,
    y: &mut Tensor,
    table: ExpertTable,
) -> Result<(), Error> {
    const OP: &str = "linear.moe_select_fp8_w8a8";
    let fan = selected(OP, x, routes, y)?;
    let n = stated(OP, nonzero(OP, "N, the bank's output width", y.width)?)?;
    if !fp8_select_takes(x, y.width) || experts == 0 {
        return Err(refuse(
            OP,
            "the fp8 select takes bf16 rows, K in 512s (128s on Hopper) and N in 128s",
        ));
    }
    let (xq, xe) = quantize_rows_e4m3b128(ctx, OP, x)?;
    let act_div = if fan.by_token { fan.top_k } else { 1 };
    let per = fan.route_count.div_ceil(experts);
    // On Hopper, wgmma (sm_90a): an expert's slice 32 routes, or 64 past an
    // average of 32, so a busy expert's routes rarely spill into a second read
    // of its codes; a decode's widest pass (512 rows of 8 routes over 128
    // experts) averages 32, where 64-route slices sit half empty and ran 9%
    // slower a step at 384 to 492 rows.
    // A prefill's busy experts on the warp-specialized GEMM
    // (`kernel.moe.fp8a8_ws_from`): 128 routes by 128 weight rows a CTA.
    let ws_from = ctx.tuning().fp8a8_ws_from();
    if hopper_wgmma() && ws_from > 0 && per >= ws_from {
        // The weight rows by TMA, persistent (`kernel.moe.fp8a8_tma`), on a
        // bank the device holds (a streamed table may name host memory).
        if ctx.tuning().fp8a8_tma()
            && !table.streams()
            && y.width.is_multiple_of(256)
            && !ctx.tuning().fp8a8_ws_narrow()
        {
            use crate::kernels_cuda::linear::gemm_sm100::{Map, encode};
            use cudarc::driver::sys as dr;
            let stages: u32 = 4;
            let RouteOrder {
                order,
                offsets,
                work,
                work_cap,
            } = route_order_sliced(
                ctx,
                OP,
                routes,
                &fan,
                experts,
                128,
                true,
                if KEEP_NEXT.with(core::cell::Cell::get) {
                    Share::Keep
                } else {
                    Share::Take
                },
            )?;
            let table = stage_misses(ctx, OP, offsets, experts, 128, fan.route_count, table)?;
            // Under a table the map spans its window, each expert's codes
            // a whole number of K-byte rows past its base.
            let (map_base, map_rows) = map_window(OP, table, codes, experts * y.width, x.width)?;
            let map_w = encode(Map {
                ptr: map_base,
                ty: dr::CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_UINT8,
                dims: [x.width, map_rows, 0],
                strides: [u64::from(x.width), 0],
                boxes: [128, 128, 1],
                swizzle: dr::CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B,
            })?;
            let ctas = (work_cap * (y.width / 256)).min(ctx.multiprocessors().unwrap_or(132));
            // The jobs' ticket, zero at each fire.
            let ticket = ctx.scratch(OP, TMA_TICKET, 4)? as u64;
            // SAFETY: the 4 bytes just taken, on this context's stream.
            let code = unsafe {
                cudarc::runtime::sys::cudaMemsetAsync(ticket as *mut _, 0, 4, ctx.stream().cast())
            };
            if code != cudarc::runtime::sys::cudaError::cudaSuccess {
                return Err(refuse(OP, format!("cudaMemsetAsync answered {code:?}")));
            }
            return ctx.fire(
                OP,
                Fire::at(kernel(
                    SELECT_SM90,
                    &format!("::pie::linear::moe_select_fp8a8_tma<{stages}>"),
                ))
                .apply(
                    Launch::grid([ctas, 1, 1], [384, 1, 1])
                        .smem(stages * 49152 + 1024 + 192 + 32768),
                ),
                &[
                    ArgValue::of(&map_w),
                    ArgValue::Ptr(xq),
                    ArgValue::Ptr(xe),
                    ArgValue::Ptr(order),
                    ArgValue::Ptr(offsets),
                    ArgValue::Ptr(work),
                    ArgValue::Ptr(atoms),
                    y.arg(),
                    act_div.arg(),
                    n.arg(),
                    stated(OP, x.width)?.arg(),
                    stated(OP, experts)?.arg(),
                    ArgValue::Ptr(ticket),
                    ArgValue::Ptr(table.at()),
                    ArgValue::Ptr(map_base),
                ],
            );
        }
        // Two 128-row halves a CTA where N is whole 256s (the routes' rows
        // read half as often), four stages; one, six stages.
        let halves: u32 = if y.width.is_multiple_of(256) && !ctx.tuning().fp8a8_ws_narrow() {
            2
        } else {
            1
        };
        let stages: u32 = if halves == 2 { 4 } else { 6 };
        let RouteOrder {
            order,
            offsets,
            work,
            work_cap,
        } = route_order_sliced(
            ctx,
            OP,
            routes,
            &fan,
            experts,
            128,
            true,
            if KEEP_NEXT.with(core::cell::Cell::get) {
                Share::Keep
            } else {
                Share::Take
            },
        )?;
        let table = stage_misses(ctx, OP, offsets, experts, 128, fan.route_count, table)?;
        return ctx.fire(
            OP,
            Fire::at(kernel(
                SELECT_SM90,
                &format!("::pie::linear::moe_select_fp8a8_wsgemm<{stages}, {halves}>"),
            ))
            .apply(
                Launch::grid([work_cap, y.width / (128 * halves), 1], [384, 1, 1])
                    .smem(stages * 16384 * (1 + halves) + 1024 + 128),
            ),
            &[
                ArgValue::Ptr(xq),
                ArgValue::Ptr(xe),
                ArgValue::Ptr(order),
                ArgValue::Ptr(offsets),
                ArgValue::Ptr(work),
                ArgValue::Ptr(codes),
                ArgValue::Ptr(atoms),
                y.arg(),
                act_div.arg(),
                n.arg(),
                stated(OP, x.width)?.arg(),
                stated(OP, experts)?.arg(),
                ArgValue::Ptr(table.at()),
            ],
        );
    }
    if hopper_wgmma() {
        let window = (ctx.tuning().fp8a8_wgtma && !table.streams())
            .then(|| map_window(OP, table, codes, experts * y.width, x.width).ok())
            .flatten();
        let slice: u32 = if window.is_some() && per <= 8 {
            16
        } else if per <= 32 {
            32
        } else {
            64
        };
        let RouteOrder {
            order,
            offsets,
            work,
            work_cap,
        } = route_order_sliced(
            ctx,
            OP,
            routes,
            &fan,
            experts,
            slice,
            true,
            if KEEP_NEXT.with(core::cell::Cell::get) {
                Share::Keep
            } else {
                Share::Take
            },
        )?;
        let table = stage_misses(ctx, OP, offsets, experts, slice, fan.route_count, table)?;
        // `kWgStages` stages of 128 code rows and the slice's route rows, a
        // 128-code K step each, past the 1024-byte alignment.
        let smem = 3 * (128 + slice) * 128 + 1024;
        if let Some((map_base, map_rows)) = window {
            use crate::kernels_cuda::linear::gemm_sm100::{Map, encode};
            use cudarc::driver::sys as dr;
            let map_w = encode(Map {
                ptr: map_base,
                ty: dr::CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_UINT8,
                dims: [x.width, map_rows, 0],
                strides: [u64::from(x.width), 0],
                boxes: [128, 128, 1],
                swizzle: dr::CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B,
            })?;
            return ctx.fire(
                OP,
                Fire::at(kernel(
                    SELECT_SM90,
                    &format!("::pie::linear::moe_select_fp8a8_wgtma<{slice}>"),
                ))
                .apply(Launch::grid([y.width / 128, work_cap, 1], [128, 1, 1]).smem(smem + 3 * 8)),
                &[
                    ArgValue::of(&map_w),
                    ArgValue::Ptr(xq),
                    ArgValue::Ptr(xe),
                    ArgValue::Ptr(order),
                    ArgValue::Ptr(offsets),
                    ArgValue::Ptr(work),
                    ArgValue::Ptr(atoms),
                    y.arg(),
                    act_div.arg(),
                    n.arg(),
                    stated(OP, x.width)?.arg(),
                    stated(OP, experts)?.arg(),
                    ArgValue::Ptr(table.at()),
                    ArgValue::Ptr(map_base),
                ],
            );
        }
        return ctx.fire(
            OP,
            Fire::at(kernel(
                SELECT_SM90,
                &format!("::pie::linear::moe_select_fp8a8_wgmma<{slice}>"),
            ))
            .apply(Launch::grid([work_cap, y.width / 128, 1], [128, 1, 1]).smem(smem)),
            &[
                ArgValue::Ptr(xq),
                ArgValue::Ptr(xe),
                ArgValue::Ptr(order),
                ArgValue::Ptr(offsets),
                ArgValue::Ptr(work),
                ArgValue::Ptr(codes),
                ArgValue::Ptr(atoms),
                y.arg(),
                act_div.arg(),
                n.arg(),
                stated(OP, x.width)?.arg(),
                stated(OP, experts)?.arg(),
                ArgValue::Ptr(table.at()),
            ],
        );
    }
    // As the bf16 select: an expert's slice 8, 16, 32 or 64 routes.
    let nb: u32 = match per {
        0..=8 => 1,
        9..=16 => 2,
        17..=40 => 4,
        41..=64 => 8,
        _ => 16,
    };
    let wn: u32 = if nb >= 8 { 2 } else { 1 };
    let RouteOrder {
        order,
        offsets,
        work,
        work_cap,
    } = route_order_sliced(
        ctx,
        OP,
        routes,
        &fan,
        experts,
        8 * nb,
        true,
        if KEEP_NEXT.with(core::cell::Cell::get) {
            Share::Keep
        } else {
            Share::Take
        },
    )?;
    let table = stage_misses(ctx, OP, offsets, experts, 8 * nb, fan.route_count, table)?;
    // A busy expert's 128-route slices on 256-row tiles where N is whole 256s.
    if nb == 16 && y.width.is_multiple_of(256) {
        return ctx.fire(
            OP,
            Fire::at(kernel(
                SELECT_SM80,
                "::pie::linear::moe_select_fp8a8_wide<0>",
            ))
            .apply(
                Launch::grid([work_cap, y.width / 256, 1], [256, 1, 1]).smem(2 * (256 + 128) * 128),
            ),
            &[
                ArgValue::Ptr(xq),
                ArgValue::Ptr(xe),
                ArgValue::Ptr(order),
                ArgValue::Ptr(offsets),
                ArgValue::Ptr(work),
                ArgValue::Ptr(codes),
                ArgValue::Ptr(atoms),
                y.arg(),
                act_div.arg(),
                n.arg(),
                stated(OP, x.width)?.arg(),
                stated(OP, experts)?.arg(),
                0f32.arg(),
                1f32.arg(),
                ArgValue::Ptr(table.at()),
            ],
        );
    }
    ctx.fire(
        OP,
        Fire::at(kernel(
            SELECT_SM80,
            &format!("::pie::linear::moe_select_fp8a8_mma<{nb}, false, {wn}>"),
        ))
        .apply(
            Launch::grid([work_cap, y.width.div_ceil(128), 1], [128 * wn, 1, 1])
                .smem(fp8_mma_smem(nb)),
        ),
        &[
            ArgValue::Ptr(xq),
            ArgValue::Ptr(xe),
            ArgValue::Ptr(order),
            ArgValue::Ptr(offsets),
            ArgValue::Ptr(work),
            ArgValue::Ptr(codes),
            ArgValue::Ptr(atoms),
            y.arg(),
            ArgValue::ABSENT,
            act_div.arg(),
            n.arg(),
            stated(OP, x.width)?.arg(),
            stated(OP, experts)?.arg(),
            stated(OP, x.rows)?.arg(),
            ArgValue::Ptr(table.at()),
        ],
    )
}

/// `y = q(x) . W^T` for one 128x128-block FP8 plane (W8A8) on sm_120a's
/// block-scaled mma.sync, the rows' and the plane's exponents applied in the
/// MMA (`linear/moe/select_fp8_sm120.cu`). `Ok(false)` off sm_120a, or for a shape
/// it does not take.
#[cfg(feature = "cuda")]
pub fn matmul_fp8_scaled(
    ctx: &Ctx,
    x: Tensor,
    codes: u64,
    atoms: u64,
    y: &mut Tensor,
) -> Result<bool, Error> {
    const OP: &str = "linear.matmul_fp8_scaled";
    if !crate::kernels_cuda::jit::cache::features().warp_block_scale
        || x.dtype != Dtype::Bf16
        || y.dtype != Dtype::Bf16
        || x.rows == 0
        || y.rows != x.rows
        || !x.width.is_multiple_of(128)
        || !y.width.is_multiple_of(8)
    {
        return Ok(false);
    }
    let (xq, xe) = quantize_rows_e4m3b128(ctx, OP, x)?;
    // 128 rows by 256 columns a CTA, two stages, for a prefill's rows; 128 by
    // 128, three stages, where those still fill four waves; else 64 by 64, two
    // CTAs an SM (a decode batch's 512 rows over a 13824-wide plane).
    let sms = ctx.multiprocessors().unwrap_or(132);
    let (shape, rows, cols, stages, threads) = if x.rows >= 2048 {
        ("2, 4, 4, 8, 2", 128, 256, 2, 256)
    } else if x.rows.div_ceil(128) * y.width.div_ceil(128) >= 4 * sms {
        ("2, 4, 4, 4, 3", 128, 128, 3, 256)
    } else {
        ("2, 2, 2, 4, 3", 64, 64, 3, 128)
    };
    ctx.fire(
        OP,
        Fire::at(kernel(
            SELECT_FP8_SM120,
            &format!("::pie::linear::fp8_dense_scaled<{shape}>"),
        ))
        .apply(
            Launch::grid(
                [y.width.div_ceil(cols), x.rows.div_ceil(rows), 1],
                [threads, 1, 1],
            )
            .smem(stages * (rows + cols) * 128),
        ),
        &[
            ArgValue::Ptr(xq),
            ArgValue::Ptr(xe),
            ArgValue::Ptr(codes),
            ArgValue::Ptr(atoms),
            y.arg(),
            stated(OP, x.rows)?.arg(),
            stated(OP, y.width)?.arg(),
            stated(OP, x.width)?.arg(),
        ],
    )?;
    Ok(true)
}

/// [`select_fp8_w8a8`] over a gate-up bank (`2 y.width` rows, the gate
/// half first) with its GLU landed in the epilogue, where a busy expert's
/// fire takes the 256x128 tiles off wgmma; `false`, nothing fired, elsewhere.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn select_fp8_w8a8_glu(
    ctx: &Ctx,
    x: Tensor,
    codes: u64,
    atoms: u64,
    experts: u32,
    routes: Tensor,
    y: &mut Tensor,
    glu: crate::kernels_cuda::linear::gemm_sm100::Glu,
    table: ExpertTable,
) -> Result<bool, Error> {
    const OP: &str = "fused.moe_select_fp8_w8a8_glu";
    let fan = selected(OP, x, routes, y)?;
    let n = 2 * nonzero(OP, "the GLU's width", y.width)?;
    if hopper_wgmma()
        || experts == 0
        || !fp8_w8a8_takes(x, n)
        || !n.is_multiple_of(256)
        || fan.route_count.div_ceil(experts) <= 64
    {
        return Ok(false);
    }
    let (code, limit, alpha) = glu_code(OP, Some(glu))?;
    let (xq, xe) = quantize_rows_e4m3b128(ctx, OP, x)?;
    let act_div = if fan.by_token { fan.top_k } else { 1 };
    let RouteOrder {
        order,
        offsets,
        work,
        work_cap,
    } = route_order_sliced(
        ctx,
        OP,
        routes,
        &fan,
        experts,
        128,
        true,
        if KEEP_NEXT.with(core::cell::Cell::get) {
            Share::Keep
        } else {
            Share::Take
        },
    )?;
    let table = stage_misses(ctx, OP, offsets, experts, 128, fan.route_count, table)?;
    ctx.fire(
        OP,
        Fire::at(kernel(
            SELECT_SM80,
            &format!("::pie::linear::moe_select_fp8a8_wide<{code}>"),
        ))
        .apply(Launch::grid([work_cap, n / 256, 1], [256, 1, 1]).smem(2 * (256 + 128) * 128)),
        &[
            ArgValue::Ptr(xq),
            ArgValue::Ptr(xe),
            ArgValue::Ptr(order),
            ArgValue::Ptr(offsets),
            ArgValue::Ptr(work),
            ArgValue::Ptr(codes),
            ArgValue::Ptr(atoms),
            y.arg(),
            act_div.arg(),
            stated(OP, n)?.arg(),
            stated(OP, x.width)?.arg(),
            stated(OP, experts)?.arg(),
            limit.arg(),
            alpha.arg(),
            ArgValue::Ptr(table.at()),
        ],
    )?;
    Ok(true)
}

/// `y = q(x) . W^T` for one 128x128-block FP8 plane (W8A8) on mma.sync, off
/// tcgen05: [`select_fp8_w8a8`]'s kernel over the rows in order.
#[cfg(feature = "cuda")]
pub fn matmul_fp8_w8a8(
    ctx: &Ctx,
    x: Tensor,
    codes: u64,
    atoms: u64,
    y: &mut Tensor,
) -> Result<(), Error> {
    const OP: &str = "linear.matmul_fp8_w8a8";
    if !fp8_w8a8_takes(x, y.width) || y.rows != x.rows || y.dtype != Dtype::Bf16 {
        return Err(refuse(
            OP,
            "the fp8 matmul takes bf16 rows, K in 512s and N in 128s",
        ));
    }
    if x.rows == 0 {
        return Ok(());
    }
    let (xq, xe) = quantize_rows_e4m3b128(ctx, OP, x)?;
    let nb: u32 = match x.rows {
        0..=8 => 1,
        9..=16 => 2,
        17..=32 => 4,
        _ => 8,
    };
    // K split where the plane's row blocks and the row slices leave the
    // multiprocessors short of two CTAs each: every code still read once.
    let sms = ctx.multiprocessors().unwrap_or(132);
    let ctas = x.rows.div_ceil(8 * nb) * y.width.div_ceil(128);
    let splits = (2 * sms / ctas.max(1)).clamp(1, 8).min(x.width / 128);
    let count = x.rows as usize * y.width as usize;
    let part = if splits > 1 {
        debug_assert!(
            (splits as usize * count * 4) as u64 <= w8a8_part_bytes(x.rows, y.width, x.width)
        );
        ctx.scratch_stream(OP, W8A8_PART, splits as usize * count * 4)? as u64
    } else {
        0
    };
    ctx.fire(
        OP,
        Fire::at(kernel(
            SELECT_SM80,
            &format!("::pie::linear::moe_select_fp8a8_mma<{nb}, true>"),
        ))
        .apply(
            Launch::grid(
                [x.rows.div_ceil(8 * nb), y.width.div_ceil(128), splits],
                [128, 1, 1],
            )
            .smem(fp8_mma_smem(nb)),
        ),
        &[
            ArgValue::Ptr(xq),
            ArgValue::Ptr(xe),
            ArgValue::ABSENT,
            ArgValue::ABSENT,
            ArgValue::ABSENT,
            ArgValue::Ptr(codes),
            ArgValue::Ptr(atoms),
            y.arg(),
            ArgValue::Ptr(part),
            1i32.arg(),
            stated(OP, y.width)?.arg(),
            stated(OP, x.width)?.arg(),
            1i32.arg(),
            stated(OP, x.rows)?.arg(),
            ArgValue::Ptr(0),
        ],
    )?;
    if splits == 1 {
        return Ok(());
    }
    let quads = u32::try_from(count / 4).map_err(|_| refuse(OP, "too many outputs"))?;
    ctx.fire(
        OP,
        Fire::at(kernel(SELECT_SM80, "::pie::linear::fp8a8_fold"))
            .apply(Launch::grid([quads.div_ceil(256), 1, 1], [256, 1, 1])),
        &[
            ArgValue::Ptr(part),
            y.arg(),
            (count as i64).arg(),
            stated(OP, splits)?.arg(),
        ],
    )
}

/// [`matmul_fp8_w8a8`] for a prefill's rows on an Ada: the routed select's
/// 256x128 tiles over the rows in order (W8A8, as SGLang runs a block-FP8
/// plane there). `Ok(false)` elsewhere, or for a shape it does not take.
#[cfg(feature = "cuda")]
pub fn matmul_fp8_w8a8_wide(
    ctx: &Ctx,
    x: Tensor,
    codes: u64,
    atoms: u64,
    y: &mut Tensor,
) -> Result<bool, Error> {
    const OP: &str = "linear.matmul_fp8_w8a8_wide";
    if crate::kernels_cuda::jit::cache::arch() != Some("sm_89")
        || x.rows == 0
        || !fp8_w8a8_takes(x, y.width)
        || !y.width.is_multiple_of(256)
        || y.rows != x.rows
        || y.dtype != Dtype::Bf16
    {
        return Ok(false);
    }
    let (xq, xe) = quantize_rows_e4m3b128(ctx, OP, x)?;
    ctx.fire(
        OP,
        Fire::at(kernel(
            SELECT_SM80,
            "::pie::linear::moe_select_fp8a8_wide<0, true>",
        ))
        .apply(
            Launch::grid([x.rows.div_ceil(128), y.width / 256, 1], [256, 1, 1])
                .smem(2 * (256 + 128) * 128),
        ),
        &[
            ArgValue::Ptr(xq),
            ArgValue::Ptr(xe),
            ArgValue::ABSENT,
            ArgValue::ABSENT,
            ArgValue::ABSENT,
            ArgValue::Ptr(codes),
            ArgValue::Ptr(atoms),
            y.arg(),
            1i32.arg(),
            stated(OP, y.width)?.arg(),
            stated(OP, x.width)?.arg(),
            stated(OP, x.rows)?.arg(),
            0f32.arg(),
            1f32.arg(),
            ArgValue::Ptr(0),
        ],
    )?;
    Ok(true)
}

/// Three stages of 128 weight rows and 8 nb route rows, each a 128-code K
/// step padded by 16 bytes (`kFp8a8Stages`).
#[cfg(feature = "cuda")]
pub(super) const fn fp8_mma_smem(nb: u32) -> u32 {
    (if nb == 16 { 2 } else { 3 }) * (128 + 8 * nb) * (128 + 16)
}

/// A routed select over a block-FP8 bank (`experts x n x k` e4m3 codes at
/// `codes`, one ue8m0 exponent a weight row a `gran` columns in atoms at
/// `atoms`) against bf16 activations (W8A16, `linear/moe_w8.cuh`), with the
/// GLU in its epilogue where `glu` says: the select where there are no FP8
/// tensor cores.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn select_fp8_w8a16(
    ctx: &Ctx,
    op: &'static str,
    x: Tensor,
    codes: u64,
    atoms: u64,
    experts: u32,
    gran: u32,
    routes: Tensor,
    y: &mut Tensor,
    glu: Option<crate::kernels_cuda::linear::gemm_sm100::Glu>,
    table: ExpertTable,
) -> Result<(), Error> {
    const THREADS: u32 = 128;
    let depth = ctx.tuning().fp8_mma_depth();
    let fan = selected(op, x, routes, y)?;
    if x.dtype != Dtype::Bf16 || y.dtype != Dtype::Bf16 {
        return Err(refuse(op, "a W8A16 select reads and lands bf16 rows"));
    }
    if !matches!(gran, 32 | 128) || !x.width.is_multiple_of(64) {
        return Err(refuse(
            op,
            format!(
                "a W8A16 select walks whole 64s of K in {gran}-wide blocks, not K {}",
                x.width
            ),
        ));
    }
    let (code, limit, alpha) = glu_code(op, glu)?;
    let bank_rows = if glu.is_some() { 2 * y.width } else { y.width };
    let experts = experts.clamp(1, EXPERT_CAP);
    let k = stated(op, x.width)?;
    let n = stated(op, nonzero(op, "N, the bank's output width", bank_rows)?)?;
    let inter = stated(op, y.width)?;
    let act_div = if fan.by_token { fan.top_k } else { 1 };
    let SelectPlan {
        nb,
        tiled,
        tiles,
        ksplit,
        order,
    } = select_plan(
        ctx,
        op,
        routes,
        &fan,
        experts,
        y,
        glu.is_some(),
        fan.route_count >= FP8_GEMM_FROM,
        ctx.tuning().fp8_mma_fill(),
        None,
    )?;
    let table = stage_misses(
        ctx,
        op,
        order.offsets,
        experts,
        8 * nb,
        fan.route_count,
        table,
    )?;
    let fire = if tiled {
        // Three stages of 64 routes' activations and 128 rows' codes, 64 of
        // K, and the widened tile: two CTAs an SM.
        const STAGES: u32 = 3;
        const WN: u32 = 2;
        let cols = if glu.is_some() { 64 } else { 128 };
        Fire::at(kernel(
            SELECT_SM80,
            &format!("::pie::linear::moe_select_fp8_gemm<{STAGES}, {code}, {gran}, {WN}>"),
        ))
        .apply(
            Launch::grid([order.work_cap, y.width.div_ceil(cols), 1], [64 * WN, 1, 1])
                .smem(STAGES * (64 * 128 + 128 * 64) + 128 * 128),
        )
    } else {
        let cols = if glu.is_some() { 64 } else { 64 * tiles };
        Fire::at(kernel(SELECT_SM80, &format!(
                "::pie::linear::moe_select_fp8_mma<{nb}, {depth}, {code}, {gran}, {tiles}, {ksplit}>"
            )))
        .apply(Launch::grid(
            [order.work_cap, y.width.div_ceil(cols), 1],
            [THREADS * ksplit, 1, 1],
        ))
    };
    ctx.fire(
        op,
        fire,
        &[
            x.arg(),
            ArgValue::Ptr(order.order),
            ArgValue::Ptr(order.offsets),
            ArgValue::Ptr(order.work),
            ArgValue::Ptr(codes),
            ArgValue::Ptr(atoms),
            y.arg(),
            act_div.arg(),
            n.arg(),
            k.arg(),
            stated(op, experts)?.arg(),
            inter.arg(),
            limit.arg(),
            alpha.arg(),
            ArgValue::Ptr(table.at()),
        ],
    )
}

/// The most rows [`matmul_grouped_fp8`] takes: the MMA's eight columns.
/// Past them cuBLAS's bf16 leads (mma.sync's fp8 at 16, 32 and 64 rows
/// took 20, 30 and 58 us to its 14 to 15, staged or split as it might be).
pub const GROUPED_FP8_ROWS: u32 = 8;

/// A grouped projection on fp8 planes (DeepSeek-V4's `wo_a`):
/// `y[r, g*n ..] = q(x[r, g*k .. g*k + k]) . w_g^T`, each plane e4m3 under a
/// ue8m0 exponent a 128x128 block, `q` the rows' e4m3 1x128 quantization, in
/// one launch on mma.sync. At most [`GROUPED_FP8_ROWS`] rows; `k` whole 512s,
/// `n` whole 64s.
#[cfg(feature = "cuda")]
pub fn matmul_grouped_fp8(
    ctx: &Ctx,
    x: Tensor,
    codes: u64,
    scales: u64,
    y: &mut Tensor,
    groups: u32,
) -> Result<(), Error> {
    // Four 16-row tiles a CTA, K in quarters a tile, two steps of codes in
    // flight a warp (measured against cuBLAS's bf16 at DeepSeek-V4-Flash).
    matmul_grouped_fp8_with(ctx, x, codes, scales, y, groups, Fp8Shape::GROUPED)
}

/// How [`matmul_grouped_fp8_with`] lays a plane's rows and K over a CTA.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp8Shape {
    /// 16-row tiles of the plane a CTA.
    pub tiles: u32,
    /// Warps a tile, each a share of K (`k` whole `128 split`s).
    pub split: u32,
    /// 128-wide steps of codes in flight a warp.
    pub depth: u32,
}

impl Fp8Shape {
    /// DeepSeek-V4's grouped output projection's.
    pub const GROUPED: Fp8Shape = Fp8Shape {
        tiles: 4,
        split: 4,
        depth: 2,
    };
}

/// The CTA shape a dense fp8b128 projection (`n x k`) at `rows` decode rows
/// runs [`matmul_grouped_fp8_with`] in where it leads the tcgen05 GEMM and the
/// fp8 GEMV; `None` where one of those does (DeepSeek-V4-Flash, measured).
#[must_use]
pub fn dense_fp8_shape(rows: u32, n: u32, k: u32) -> Option<Fp8Shape> {
    let big = u64::from(n) * u64::from(k) >= 32 << 20;
    let shape = |tiles, split, depth| Fp8Shape {
        tiles,
        split,
        depth,
    };
    let picked = match rows {
        0 | 1 => return None,
        2..=4 if n <= 1024 => return None,
        2..=4 if big && n >= 16384 => shape(2, 4, 2),
        _ if rows > GROUPED_FP8_ROWS => return None,
        5.. if big => return None,
        _ if n >= 8192 => shape(4, 4, 2),
        5.. if n <= 1024 => shape(1, 8, 4),
        _ => shape(2, 8, 2),
    };
    (k.is_multiple_of(128 * picked.split) && n.is_multiple_of(16 * picked.tiles)).then_some(picked)
}

/// [`matmul_grouped_fp8`] in the CTA shape `shape` (`k` whole `128
/// shape.split`s, `n` whole `16 shape.tiles`s).
#[cfg(feature = "cuda")]
pub fn matmul_grouped_fp8_with(
    ctx: &Ctx,
    x: Tensor,
    codes: u64,
    scales: u64,
    y: &mut Tensor,
    groups: u32,
    shape: Fp8Shape,
) -> Result<(), Error> {
    const OP: &str = "linear.matmul_grouped";
    let Fp8Shape {
        tiles,
        split,
        depth,
    } = shape;
    if x.dtype != Dtype::Bf16 || y.dtype != Dtype::Bf16 {
        return Err(refuse(OP, "the fp8 grouped leg reads and lands bf16 rows"));
    }
    if groups == 0
        || !x.width.is_multiple_of(groups)
        || !y.width.is_multiple_of(groups)
        || x.rows != y.rows
    {
        return Err(refuse(OP, "the groups do not divide the rows' widths"));
    }
    let (k, n) = (x.width / groups, y.width / groups);
    if !k.is_multiple_of(128 * split) || !n.is_multiple_of(16 * tiles) || y.rows > GROUPED_FP8_ROWS
    {
        return Err(refuse(
            OP,
            format!(
                "the fp8 grouped leg takes K in whole {}s, N in whole {}s and at most \
                 {GROUPED_FP8_ROWS} rows, not {} rows of [{n}, {k}]",
                128 * split,
                16 * tiles,
                y.rows
            ),
        ));
    }
    if y.rows == 0 {
        return Ok(());
    }
    // The rows' codes (padded 16 bytes a row) and exponents, or the
    // tiles' sums of K handed across, whichever is more.
    let smem = (y.rows * (k + 16) + y.rows * (k / 128) * 4).max(tiles * (split - 1) * 4 * 32 * 4);
    ctx.fire(
        OP,
        Fire::at(kernel(
            SELECT_SM80,
            &format!(
                "::pie::linear::grouped_mma_fp8b128<::pie::i32({tiles}), ::pie::i32({split}), \
                 ::pie::i32({depth})>"
            ),
        ))
        .apply(Launch::grid([n / (16 * tiles), groups, 1], [32 * split * tiles, 1, 1]).smem(smem)),
        &[
            ArgValue::Ptr(codes),
            ArgValue::Ptr(scales),
            x.arg(),
            y.arg(),
            stated(OP, y.rows)?.arg(),
            stated(OP, n)?.arg(),
            stated(OP, k)?.arg(),
            stated(OP, groups)?.arg(),
        ],
    )
}

/// A bf16 plane `[rows, k]` as fp8b128: e4m3 codes at `codes`, each 128x128
/// block's ue8m0 exponent spread in tcgen05's atoms at `atoms`. The exponent
/// is the least that holds the block's amax (DeepSeek's rule).
#[cfg(feature = "cuda")]
pub fn quantize_fp8b128(ctx: &Ctx, src: Tensor, codes: u64, atoms: u64) -> Result<(), Error> {
    const OP: &str = "linear.quantize_fp8b128";
    if src.dtype != Dtype::Bf16
        || !src.rows.is_multiple_of(128)
        || !src.width.is_multiple_of(128)
        || src.rows == 0
    {
        return Err(refuse(
            OP,
            format!(
                "quantizes a bf16 plane of whole 128x128 blocks, not {} x {} {:?}",
                src.rows, src.width, src.dtype
            ),
        ));
    }
    ctx.fire(
        OP,
        Fire::at(kernel(ACT_QUANT, "::pie::linear::quantize_fp8b128")).apply(Launch::grid(
            [src.width / 128, src.rows / 128, 1],
            [256, 1, 1],
        )),
        &[
            src.arg(),
            ArgValue::Ptr(codes),
            ArgValue::Ptr(atoms),
            stated(OP, src.rows)?.arg(),
            stated(OP, src.width)?.arg(),
        ],
    )
}

/// An MXFP4 bank (`rows` rows of `k` codes, an e8m0 scale a 32) as fp8b128
/// at `codes` and `atoms` ([`quantize_fp8b128`]) through bf16 at `wide`
/// (`rows * k * 2` bytes): each value exactly where its block's scales lie
/// within 2^14 of each other.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn mxfp4_to_fp8b128(
    ctx: &Ctx,
    src_codes: u64,
    src_scales: u64,
    rows: u32,
    k: u32,
    wide: u64,
    codes: u64,
    atoms: u64,
) -> Result<(), Error> {
    const OP: &str = "linear.mxfp4_to_fp8b128";
    let count = u64::from(rows) * u64::from(k);
    let threads = u32::try_from(count.div_ceil(8))
        .map_err(|_| refuse(OP, "the bank's 8-code runs pass a 32-bit launch"))?;
    ctx.fire(
        OP,
        Fire::at(kernel(DEQUANT, "::pie::linear::dequantize_mxfp4"))
            .apply(Launch::flat(threads, 256)),
        &[
            ArgValue::Ptr(src_codes),
            ArgValue::Ptr(src_scales),
            ArgValue::Ptr(wide),
            (count as i64).arg(),
        ],
    )?;
    quantize_fp8b128(ctx, Tensor::new(wide, rows, k, Dtype::Bf16), codes, atoms)
}

/// An MXFP4 bank (`rows` rows of `k` codes, an e8m0 scale a 32) as bf16 at
/// `out` (`rows * k * 2` bytes), each value exactly the code times its
/// block's scale.
#[cfg(feature = "cuda")]
pub fn mxfp4_to_bf16(
    ctx: &Ctx,
    src_codes: u64,
    src_scales: u64,
    rows: u32,
    k: u32,
    out: u64,
) -> Result<(), Error> {
    const OP: &str = "linear.mxfp4_to_bf16";
    let count = u64::from(rows) * u64::from(k);
    let threads = u32::try_from(count.div_ceil(8))
        .map_err(|_| refuse(OP, "the bank's 8-code runs pass a 32-bit launch"))?;
    ctx.fire(
        OP,
        Fire::at(kernel(DEQUANT, "::pie::linear::dequantize_mxfp4"))
            .apply(Launch::flat(threads, 256)),
        &[
            ArgValue::Ptr(src_codes),
            ArgValue::Ptr(src_scales),
            ArgValue::Ptr(out),
            (count as i64).arg(),
        ],
    )
}

/// An fp8b128 plane (`codes` `[rows, k]`, each 128x128 block's exponent
/// spread to its rows in tcgen05's atoms at `atoms`) as bf16 at `out`, each
/// value exactly: the bf16 [`quantize_fp8b128`] read.
#[cfg(feature = "cuda")]
pub fn dequantize_fp8b128(
    ctx: &Ctx,
    codes: u64,
    atoms: u64,
    out: u64,
    rows: u32,
    k: u32,
) -> Result<(), Error> {
    const OP: &str = "linear.dequantize_fp8b128";
    if !k.is_multiple_of(128) {
        return Err(refuse(OP, format!("K {k} is not whole 128-wide blocks")));
    }
    let threads = u32::try_from((u64::from(rows) * u64::from(k)).div_ceil(16))
        .map_err(|_| refuse(OP, "the plane's 16-code runs pass a 32-bit launch"))?;
    ctx.fire(
        OP,
        Fire::at(kernel(DEQUANT, "::pie::linear::dequantize_fp8b128"))
            .apply(Launch::flat(threads, 256)),
        &[
            ArgValue::Ptr(codes),
            ArgValue::Ptr(atoms),
            ArgValue::Ptr(out),
            stated(OP, rows)?.arg(),
            stated(OP, k)?.arg(),
        ],
    )
}

/// A grouped projection whose routes send row group `g` to bank `g`: one
/// strided batched bf16 GEMM, `x` `[rows, groups * k]`, `w`
/// `[groups * n, k]`, `y` `[rows, groups * n]`.
#[cfg(feature = "cuda")]
pub fn matmul_grouped_strided(
    ctx: &Ctx,
    x: Tensor,
    w: Tensor,
    y: &mut Tensor,
    groups: u32,
) -> Result<(), Error> {
    use cudarc::cublas::sys::{
        cublasComputeType_t, cublasContext, cublasGemmAlgo_t, cublasGemmStridedBatchedEx,
        cublasOperation_t, cublasStatus_t, cudaDataType,
    };
    const OP: &str = "linear.matmul_grouped";
    if x.dtype != Dtype::Bf16 || w.dtype != Dtype::Bf16 || y.dtype != Dtype::Bf16 {
        return Err(refuse(OP, "the strided grouped leg reads and lands bf16"));
    }
    if groups == 0
        || !x.width.is_multiple_of(groups)
        || !y.width.is_multiple_of(groups)
        || x.rows != y.rows
    {
        return Err(refuse(OP, "the groups do not divide the rows' widths"));
    }
    let k = x.width / groups;
    let n = y.width / groups;
    if u64::from(w.rows) * u64::from(w.width) != u64::from(groups) * u64::from(n) * u64::from(k) {
        return Err(refuse(
            OP,
            format!(
                "the plane is [{}, {}], not {groups} groups of [{n}, {k}]",
                w.rows, w.width
            ),
        ));
    }
    if y.rows == 0 {
        return Ok(());
    }
    // One row (a decode's) as one GEMV over every group's rows, where the
    // profile says (`kernel.gemm.grouped_gemv`): batched cuBLAS spends its
    // few CTAs on a plane a GEMV streams at full bandwidth.
    if ctx.tuning().grouped_gemv()
        && y.rows == 1
        && k.is_multiple_of(8)
        && [x.ptr, w.ptr].iter().all(|p| p.is_multiple_of(16))
    {
        let rows = groups * n;
        return ctx.fire(
            OP,
            Fire::at(kernel(
                GEMV,
                "::pie::linear::gemv_bf16_grouped_kernel<::pie::i32(4)>",
            ))
            .apply(Launch::grid([rows.div_ceil(4), 1, 1], [32, 4, 1])),
            &[
                w.arg(),
                x.arg(),
                y.arg(),
                stated(OP, rows)?.arg(),
                stated(OP, k)?.arg(),
                stated(OP, n)?.arg(),
            ],
        );
    }
    let int =
        |v: u32| i32::try_from(v).map_err(|_| refuse(OP, "an extent past the int cuBLAS takes"));
    let handle = ctx.cublas(OP)?.cast::<cublasContext>();
    let alpha = 1.0f32;
    let beta = 0.0f32;
    // Column-major: Y_g^T = W_g (op T) x X_g^T.
    let status = if crate::kernels_cuda::sizing::active() {
        // A size-only walk (`crate::kernels_cuda::sizing`) runs no product.
        cublasStatus_t::CUBLAS_STATUS_SUCCESS
    } else {
        // SAFETY: `handle` is this context's live cuBLAS handle bound to its stream;
        // the planes hold what the extents say.
        unsafe {
            cublasGemmStridedBatchedEx(
                handle,
                cublasOperation_t::CUBLAS_OP_T,
                cublasOperation_t::CUBLAS_OP_N,
                int(n)?,
                int(y.rows)?,
                int(k)?,
                core::ptr::from_ref(&alpha).cast(),
                w.ptr as usize as *const core::ffi::c_void,
                cudaDataType::CUDA_R_16BF,
                int(k)?,
                i64::from(n) * i64::from(k),
                x.ptr as usize as *const core::ffi::c_void,
                cudaDataType::CUDA_R_16BF,
                int(x.width)?,
                i64::from(k),
                core::ptr::from_ref(&beta).cast(),
                y.ptr as usize as *mut core::ffi::c_void,
                cudaDataType::CUDA_R_16BF,
                int(y.width)?,
                i64::from(n),
                int(groups)?,
                cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            )
        }
    };
    if status == cublasStatus_t::CUBLAS_STATUS_SUCCESS {
        Ok(())
    } else {
        Err(refuse(
            OP,
            format!("`cublasGemmStridedBatchedEx` answered {}", status as i32),
        ))
    }
}
