//! Host-only: fallback launcher and helpers for `kernels/cuda/linear/moe/select_fp4_*.cu`
//! (per-route MXFP4/NVFP4/MLXU4 owned on CUDA by `kernels/cuda/linear/linear.poem` for `linear.moe_select_quant`).

use super::*;
use crate::kernels_cuda::error::Error;
use crate::kernels_cuda::jit::{
    Arg, ArgValue, Ctx, Fire, Launch, dtype_dispatch, kernel, nonzero, refuse, stated,
};
use crate::kernels_cuda::linear::affine::OffsetKind;
use crate::kernels_cuda::linear::dequant::{Planes, planes};
use crate::kernels_cuda::tensor::Tensor;
use dtype::Dtype;

/// The group of an affine 4-bit bank of bf16 factors that the tcgen05
/// GEMM takes (32, 64 or 128 codes), from its planes' widths.
#[cfg(feature = "cuda")]
pub(crate) fn affine_u4_group(x: Tensor, codes: Tensor, scales: Tensor, n: u32) -> Option<u32> {
    let (k, n) = (u64::from(x.width), u64::from(n));
    if x.dtype != Dtype::Bf16 || u64::from(codes.width) * 2 != k * n || k % 64 != 0 {
        return None;
    }
    let groups = u64::from(scales.width).checked_div(2 * n)?;
    let group = k.checked_div(groups)?;
    (groups * group == k && matches!(group, 32 | 64 | 128)).then_some(group as u32)
}

/// Whether the register-dequant MMA kernel takes a fire of `routes` routes
/// over `experts`: `kernel.moe.mxfp4_mma_from ..= kernel.moe.mxfp4_mma_until`,
/// its experts averaging `kernel.moe.mxfp4_mma_per_from` routes or more.
#[cfg(feature = "cuda")]
pub(super) fn mxfp4_mma_spans(ctx: &Ctx, routes: u32, experts: u32) -> bool {
    let t = ctx.tuning();
    t.mxfp4_mma_from() <= routes
        && routes <= t.mxfp4_mma_until()
        && routes.div_ceil(experts.clamp(1, EXPERT_CAP)) >= t.mxfp4_mma_per_from()
}

#[cfg(feature = "cuda")]
pub(super) fn nvfp4_mma_spans(ctx: &Ctx, routes: u32) -> bool {
    let t = ctx.tuning();
    t.nvfp4_mma_from() <= routes && routes <= t.nvfp4_mma_until()
}

/// Whether a routed NVFP4 select of bf16 activations (W4A16) runs the
/// register-dequant MMA kernel: resident experts, whole 32-code groups, and
/// a width `kernel.moe.nvfp4_mma_from` to `_until` takes.
#[cfg(feature = "cuda")]
pub(crate) fn nvfp4_mma_worth(
    ctx: &Ctx,
    x: Tensor,
    y: &Tensor,
    experts: ExpertTable,
    fan: &Selected,
) -> bool {
    nvfp4_mma_spans(ctx, fan.route_count)
        && (!experts.streams() || mma_streams_here())
        && x.dtype == Dtype::Bf16
        && y.dtype == Dtype::Bf16
        && x.width > 0
        && x.width.is_multiple_of(32)
}

/// The routed NVFP4 select of bf16 activations on the register-dequant MMA
/// kernel: `scales` row-major e4m3 a 16 codes, `tensor_scales` an f32 a row.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn select_nvfp4_mma(
    ctx: &Ctx,
    op: &'static str,
    x: Tensor,
    codes: Tensor,
    scales: Tensor,
    tensor_scales: Tensor,
    routes: Tensor,
    y: &mut Tensor,
    experts: ExpertTable,
) -> Result<bool, Error> {
    let fan = selected(op, x, routes, y)?;
    if !nvfp4_mma_worth(ctx, x, y, experts, &fan) {
        return Ok(false);
    }
    select_mxfp4_mma(
        ctx,
        op,
        x,
        codes,
        scales,
        None,
        routes,
        y,
        &fan,
        None,
        Some(tensor_scales),
        false,
        experts,
    )?;
    Ok(true)
}

/// Whether a routed mxfp4 select runs the register-dequant MMA kernel: bf16
/// activations, resident experts, whole 32-code blocks, and a width
/// [`mxfp4_mma_spans`] takes.
#[cfg(feature = "cuda")]
pub(crate) fn mxfp4_mma_worth(
    ctx: &Ctx,
    x: Tensor,
    y: &Tensor,
    seat: GroupSeat,
    fan: &Selected,
    experts: u32,
    table: ExpertTable,
) -> bool {
    mxfp4_mma_spans(ctx, fan.route_count, experts)
        && !seat.streams()
        && (!table.streams() || mma_streams_here())
        && x.dtype == Dtype::Bf16
        && y.dtype == Dtype::Bf16
        && x.width > 0
        && x.width.is_multiple_of(32)
}

/// Whether this device's register-dequant MMA selects take a streamed
/// table (one that may name mapped host memory): the kernels of
/// `select_fp4_sm80.cu` (every arm on Ampere, Ada and the consumer
/// Blackwells, the pipe included) read their experts through it with plain
/// and cp.async loads, which take a mapped host address as any global one;
/// Hopper's wgmma slice reads by TMA, and tcgen05's by its own path, so a
/// streamed table stays off them there.
#[cfg(feature = "cuda")]
pub(crate) fn mma_streams_here() -> bool {
    !hopper_wgmma() && !crate::kernels_cuda::linear::gemm_sm100::supported()
}

/// The fewest routes an expert averages that Hopper's staged wgmma select
/// takes from the register-held one (DeepSeek-V4-Flash's miniature at 24 a
/// 64-row decode: 11% less time a fire).
#[cfg(feature = "cuda")]
pub(super) const WGMMA_FROM: u32 = 13;

/// The fewest routes an expert averages that take Hopper's wide wgmma slice:
/// 128 routes on two warpgroups' 256 rows (gpt-oss-20b on an H100: pf32-512
/// 33.1k to 41.4k tok/s, c1024 16.6k to 18.6k).
#[cfg(feature = "cuda")]
pub(super) const WGMMA_WIDE_FROM: u32 = 128;

/// The fewest routes an expert averages that the staged slice takes on
/// `moe_select_mxfp4_mma_pipe`: below it the fire's 256-row CTAs fill the
/// card too thinly (DeepSeek-V4.1's miniature at 128 tokens: 7-30% slower,
/// at 512 even; 9-27% faster from 1024).
#[cfg(feature = "cuda")]
const PIPE_FROM: u32 = 192;

/// The stages of `moe_select_mxfp4_mma_pipe`'s ring, and a stage's bytes:
/// 64 routes' 128-code runs, 256 rows' codes and their scales.
#[cfg(feature = "cuda")]
const PIPE_STAGES: u32 = 3;
#[cfg(feature = "cuda")]
const PIPE_STAGE: u32 = 64 * 256 + 256 * 64 + 256 * 4;

/// The 128-code chunks a warp of the register-held mxfp4 select keeps in
/// flight: one, five CTAs an SM; a decode's few CTAs take more warps from
/// the K split instead.
#[cfg(feature = "cuda")]
pub(super) const MMA_DEPTH: u32 = 1;

/// The deepest K split the register-held mxfp4 select's CTA takes.
#[cfg(feature = "cuda")]
pub(super) const MMA_KSPLIT_MAX: u32 = 4;

/// The routed mxfp4 select on mma.sync, each expert's rows dequantized in
/// registers (`linear/moe_w4.cuh`); with `glu`, `y` is the GLU of the bank's
/// gate rows and the up rows after them, half the bank's width.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(super) fn select_mxfp4_mma(
    ctx: &Ctx,
    op: &'static str,
    x: Tensor,
    codes: Tensor,
    scales: Tensor,
    bias: Option<Tensor>,
    routes: Tensor,
    y: &mut Tensor,
    fan: &Selected,
    glu: Option<crate::kernels_cuda::linear::gemm_sm100::Glu>,
    tensor_scales: Option<Tensor>,
    scale_atoms: bool,
    table: ExpertTable,
) -> Result<(), Error> {
    const THREADS: u32 = 128;
    // The converts read e8m0 scales a 32 codes and no tensor scale, so an
    // NVFP4 bank (e4m3 a 16 codes, a tensor scale a row) keeps the bf16 path.
    let cvt = ctx.tuning().mxfp4_cvt()
        && crate::kernels_cuda::linear::gemm_sm100::supported()
        && tensor_scales.is_none();
    if scale_atoms && !cvt {
        return Err(refuse(
            op,
            "scales in tcgen05's atoms are read by the e2m1-convert select alone",
        ));
    }
    let (code, limit, alpha) = glu_code(op, glu)?;
    let bank_rows = if glu.is_some() { 2 * y.width } else { y.width };
    let experts = codes.rows.clamp(1, EXPERT_CAP);
    // An expert's slice is 8, 16 or 32 routes: as few 8-route blocks as the
    // average expert fills.
    let per = fan.route_count.div_ceil(experts);
    // Past `kernel.moe.mxfp4_staged_from` routes an expert, its activations staged in shared
    // memory a CTA of 64 routes (`moe_select_mxfp4_mma_staged`), so a wide
    // fire streams each expert's codes once a 64.
    // Hopper's wgmma slice from `WGMMA_FROM`: the register-held kernel's
    // 32-route block is ALU-bound past 16 routes.
    // An Ada's experts of `kernel.moe.mxfp4_run_until` routes or fewer on
    // average: `moe_select_mxfp4_mma_run`, its lanes reading 512-code runs
    // of a row (gpt-oss-120b's miniature at c128 on an L40S: 2490 to 2645 tok/s).
    let ada_run = !cvt
        && tensor_scales.is_none()
        && crate::kernels_cuda::jit::cache::arch() == Some("sm_89")
        && x.width.is_multiple_of(64);
    let staged_from = if ada_run {
        ctx.tuning().mxfp4_run_until()
    } else {
        ctx.tuning().mxfp4_staged_from()
    };
    let staged = !cvt
        && (per > staged_from
            || (hopper_wgmma() && per >= WGMMA_FROM && x.width.is_multiple_of(64)));
    let run = ada_run && !staged;
    let nvfp4_wide_from = ctx.tuning().nvfp4_wide_from();
    let wide = staged
        && hopper_wgmma()
        && x.width.is_multiple_of(64)
        && match tensor_scales {
            None => per >= WGMMA_WIDE_FROM,
            Some(_) => nvfp4_wide_from > 0 && per >= nvfp4_wide_from,
        };
    let nb: u32 = match per {
        _ if wide => 16,
        _ if staged && per <= ctx.tuning().mxfp4_staged_narrow_until() => 4,
        _ if staged => 8,
        _ if run => 4,
        0..=4 => 1,
        5..=12 => 2,
        _ => 4,
    };
    // A CTA lands 128 rows, or 64 GLU columns (their gate and up rows).
    let cols = if glu.is_some() { 64 } else { 128 };
    let k = stated(op, x.width)?;
    let n = stated(op, nonzero(op, "N, the bank's output width", bank_rows)?)?;
    let inter = stated(op, y.width)?;
    let act_div = if fan.by_token { fan.top_k } else { 1 };
    // A wide fire of a K of whole 128s takes the staged slice's eight-warp
    // ring of codes and routes (`moe_select_mxfp4_mma_pipe`), mxfp4 alone.
    let pipe = staged
        && per >= PIPE_FROM
        && !hopper_wgmma()
        && tensor_scales.is_none()
        && k % 128 == 0
        && ctx.smem_fits(PIPE_STAGES * PIPE_STAGE);
    let RouteOrder {
        order,
        offsets,
        work,
        work_cap,
    } = route_order_sliced(
        ctx,
        op,
        routes,
        fan,
        experts,
        8 * nb,
        true,
        if glu.is_some() || KEEP_NEXT.with(core::cell::Cell::get) {
            Share::Keep
        } else {
            Share::Take
        },
    )?;
    let table = stage_misses(ctx, op, offsets, experts, 8 * nb, fan.route_count, table)?;
    // A fire of a few routes splits K across a cluster of two CTAs
    // (`kernel.moe.mxfp4_cvt_ksplit_until`), each streaming half the codes.
    let ksplit = if cvt && fan.route_count <= ctx.tuning().mxfp4_cvt_ksplit_until() {
        2
    } else {
        1
    };
    let grid = [work_cap * ksplit, y.width.div_ceil(cols), 1];
    // The e2m1 converts exist on the tcgen05 Blackwells alone. Two chunks in
    // flight a warp, a window of 8 chunks of one 8-route block: four CTAs an SM.
    let fire = if cvt {
        const DEPTH: u32 = 2;
        let win = 8 / nb;
        let blocks = match nb {
            1 => 4,
            2 => 3,
            _ => 2,
        };
        Fire::at(kernel(
            SELECT_FP4_SM100,
            &format!(
                "::pie::linear::moe_select_mxfp4_cvt<{nb}, {code}, {DEPTH}, {win}, {blocks}, \
                 {ksplit}>"
            ),
        ))
        .apply(
            Launch::grid(grid, [THREADS, 1, 1])
                .smem(nb * win * 4096)
                .cluster(ksplit),
        )
    } else if staged && hopper_wgmma() && x.width.is_multiple_of(64) {
        // Hopper: the staged slice on wgmma (`moe_select_fp4_wgmma`), the
        // codes dequantized to its A registers, a warpgroup's 128 rows (64
        // GLU columns) a CTA; a K of whole 64s (gpt-oss's 2880) steps its
        // last chunk's half. Two stages where the fire's slices fill the
        // card three CTAs an SM deep (their shared memory), else three.
        let nv = tensor_scales.is_some();
        let sms = ctx.multiprocessors().unwrap_or(132);
        // A wide fire's CTA: two warpgroups' 256 rows (128 GLU columns) on a
        // 128-route slice, one CTA an SM on a three-stage ring.
        let (slice, wg) = if wide { (128, 2) } else { (64, 1) };
        let grid = [grid[0], y.width.div_ceil(cols * wg), 1];
        let ctas = fan.route_count.div_ceil(slice) * grid[1];
        let stages: u32 = if !wide && ctas >= 3 * sms - sms / 2 {
            2
        } else {
            3
        };
        let smem = stages * (slice * 256 + wg * 128 * (64 + 8)) + wg * 128 * 32 + 1024;
        Fire::at(kernel(
            SELECT_SM90,
            &format!("::pie::linear::moe_select_fp4_wgmma<{code}, {nv}, {stages}, {slice}, {wg}>"),
        ))
        .apply(Launch::grid(grid, [THREADS * wg, 1, 1]).smem(smem))
    } else if pipe {
        let cols = if glu.is_some() { 128 } else { 256 };
        let tiles = y.width.div_ceil(cols);
        Fire::at(kernel(
            SELECT_FP4_SM80,
            &format!("::pie::linear::moe_select_mxfp4_mma_pipe<{code}, {PIPE_STAGES}>"),
        ))
        .apply(Launch::grid([tiles, grid[0], 1], [256, 1, 1]).smem(PIPE_STAGES * PIPE_STAGE))
    } else if run {
        const STAGES: u32 = 4;
        const WARPS: u32 = 4;
        let grid = [grid[0], y.width.div_ceil(cols * WARPS / 4), 1];
        Fire::at(kernel(
            SELECT_FP4_SM80,
            &format!("::pie::linear::moe_select_mxfp4_mma_run<{nb}, {STAGES}, {code}, {WARPS}>"),
        ))
        .apply(
            Launch::grid(
                if act_div == 1 {
                    [grid[1], grid[0], 1]
                } else {
                    grid
                },
                [32 * WARPS, 1, 1],
            )
            .smem(STAGES * 8 * nb * 256),
        )
    } else if staged {
        const STAGES: u32 = 3;
        const WARPS: u32 = 8;
        let nv = tensor_scales.is_some();
        let grid = [grid[0], y.width.div_ceil(cols * WARPS / 4), 1];
        Fire::at(kernel(
            SELECT_FP4_SM80,
            &format!(
                "::pie::linear::moe_select_mxfp4_mma_staged<{nb}, {STAGES}, {code}, {nv}, {WARPS}>"
            ),
        ))
        .apply(
            Launch::grid(
                if act_div == 1 {
                    [grid[1], grid[0], 1]
                } else {
                    grid
                },
                [32 * WARPS, 1, 1],
            )
            .smem(STAGES * 8 * nb * 16 * 16),
        )
    } else {
        let depth = MMA_DEPTH;
        // A fire of few CTAs (a decode's routes) splits K across groups of
        // the CTA's warps, so the card's memory has warps enough to stream
        // the bank: as many as bring it to four CTAs' worth an SM.
        let sms = ctx.multiprocessors().unwrap_or(108);
        let ctas = (grid[0] * grid[1]).max(1);
        let ksplit = if nb == 1 {
            (4 * sms)
                .div_ceil(ctas)
                .next_power_of_two()
                .clamp(1, MMA_KSPLIT_MAX)
        } else {
            1
        };
        let nv = tensor_scales.is_some();
        Fire::at(kernel(
            SELECT_FP4_SM80, // NVFP4 (`nv`): an e4m3 scale a 16 codes, a tensor scale a row.
            &format!("::pie::linear::moe_select_mxfp4_mma<{nb}, {depth}, {code}, {nv}, {ksplit}>"),
        ))
        .apply(Launch::grid(grid, [THREADS * ksplit, 1, 1]))
    };
    let mut args = vec![
        x.arg(),
        ArgValue::Ptr(order),
        ArgValue::Ptr(offsets),
        ArgValue::Ptr(work),
        codes.arg(),
        scales.arg(),
        bias.map_or(ArgValue::ABSENT, |bias| bias.arg()),
        y.arg(),
        act_div.arg(),
        n.arg(),
        k.arg(),
        stated(op, experts)?.arg(),
        inter.arg(),
        limit.arg(),
        alpha.arg(),
    ];
    // The e2m1-convert kernel reads where its scales lie; the bf16 one, an
    // NVFP4 bank's tensor scales.
    if cvt {
        args.push(i32::from(scale_atoms).arg());
    } else {
        args.push(tensor_scales.map_or(ArgValue::ABSENT, |t| t.arg()));
    }
    // Where each expert's planes lie (`Planes::Mxfp4`, or `Planes::Nvfp4`).
    args.push(ArgValue::Ptr(table.at()));
    ctx.fire(op, fire, &args)
}

/// Whether the W4A8 select on sm_120a's block-scaled mma.sync takes a fire
/// of `routes` (`kernel.moe.mxfp4_w4a8_from`): bf16 rows, `k` whole 128s.
#[cfg(feature = "cuda")]
fn w4a8_takes(ctx: &Ctx, x: Tensor, routes: Tensor) -> bool {
    let from = ctx.tuning().mxfp4_w4a8_from();
    from > 0
        && routes.rows * routes.width >= from
        && x.dtype == Dtype::Bf16
        && x.width > 0
        && x.width.is_multiple_of(128)
        && crate::kernels_cuda::jit::cache::features().warp_block_scale
        && ctx.smem_fits(W4A8_STAGES * W4A8_STAGE)
}

/// The stages of `moe_select_mxfp4_w4a8`'s ring, and a stage's bytes: 64
/// routes' 128 codes (144 apart) and scales, 256 rows' 64 code bytes (80
/// apart) and scales.
#[cfg(feature = "cuda")]
const W4A8_STAGES: u32 = 3;
#[cfg(feature = "cuda")]
const W4A8_GROUPS: u32 = 2;
#[cfg(feature = "cuda")]
const W4A8_STAGE: u32 = W4A8_GROUPS * 64 * (128 + 4) + 256 * 64;

/// A routed mxfp4 select whose release quantizes its rows to e4m3 in
/// `gran`s (32 or 128), W4A8 on sm_120a's block-scaled mma.sync: `x`'s rows
/// so quantized in stream scratch (a 128's exponent spread over its 32s),
/// then `moe_select_mxfp4_w4a8` over each expert's 64-route slices.
/// `Ok(false)` where the kernel does not take the fire.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn select_mxfp4_w4a8(
    ctx: &Ctx,
    x: Tensor,
    codes: Tensor,
    scales: Tensor,
    routes: Tensor,
    y: &mut Tensor,
    gran: u32,
    table: ExpertTable,
) -> Result<bool, Error> {
    const OP: &str = "linear.moe_select_mxfp4_w4a8";
    if !(matches!(gran, 32 | 128) && y.dtype == Dtype::Bf16 && w4a8_takes(ctx, x, routes)) {
        return Ok(false);
    }
    let (op, glu, bias, (code, limit, alpha)) = (OP, false, None::<Tensor>, (0, 0.0f32, 0.0f32));
    let fan = &selected(OP, x, routes, y)?;
    // The staged kernels where the release tunes them, a contiguous bank's
    // codes by TMA, a table's by cp.async from its entries into the same
    // stages. A table's entries are 16-aligned (the pool's planes); `codes`
    // is then the bank's host copy, which no kernel reads, wherever its file
    // lays it.
    if ctx.tuning().mxfp4_w4a8_tma()
        && (table.tabled() || codes.ptr.is_multiple_of(16))
        && ctx.smem_fits(W4A8_TMA_SMEM)
    {
        return select_mxfp4_w4a8_tma(ctx, x, codes, scales, routes, y, gran, fan, table);
    }
    let (rows, kw) = (x.rows as usize, x.width as usize);
    let xq = ctx.scratch_stream(op, "linear.mxfp4_w4a8_x", rows * kw)? as u64;
    let xe = ctx.scratch_stream(op, "linear.mxfp4_w4a8_xe", rows * (kw / 32))? as u64;
    let lanes = u32::try_from(rows * (kw / 32) * 4).map_err(|_| refuse(op, "too many rows"))?;
    ctx.fire(
        op,
        Fire::at(kernel(
            SELECT_FP4_SM120,
            &format!("::pie::linear::quantize_rows_mxfp8<{gran}>"),
        ))
        .apply(Launch::grid([lanes.div_ceil(128), 1, 1], [128, 1, 1])),
        &[
            x.arg(),
            ArgValue::Ptr(xq),
            ArgValue::Ptr(xe),
            stated(op, x.rows)?.arg(),
            stated(op, x.width)?.arg(),
        ],
    )?;
    let experts = codes.rows.clamp(1, EXPERT_CAP);
    let bank_rows = if glu { 2 * y.width } else { y.width };
    let k = stated(op, x.width)?;
    let n = stated(op, nonzero(op, "N, the bank's output width", bank_rows)?)?;
    let inter = stated(op, y.width)?;
    let act_div = if fan.by_token { fan.top_k } else { 1 };
    let RouteOrder {
        order,
        offsets,
        work,
        work_cap,
    } = route_order_sliced(
        ctx,
        op,
        routes,
        fan,
        experts,
        64 * W4A8_GROUPS,
        true,
        if glu || KEEP_NEXT.with(core::cell::Cell::get) {
            Share::Keep
        } else {
            Share::Take
        },
    )?;
    let table = stage_misses(
        ctx,
        op,
        offsets,
        experts,
        64 * W4A8_GROUPS,
        fan.route_count,
        table,
    )?;
    let tiles = y.width.div_ceil(if glu { 128 } else { 256 });
    let fire = Fire::at(kernel(
        SELECT_FP4_SM120,
        &format!("::pie::linear::moe_select_mxfp4_w4a8<{code}, {W4A8_STAGES}, {W4A8_GROUPS}>"),
    ))
    .apply(
        Launch::grid(
            if act_div == 1 {
                [tiles, work_cap, 1]
            } else {
                [work_cap, tiles, 1]
            },
            [256 * W4A8_GROUPS, 1, 1],
        )
        .smem(W4A8_STAGES * W4A8_STAGE),
    );
    let args = [
        ArgValue::Ptr(xq),
        ArgValue::Ptr(xe),
        ArgValue::Ptr(order),
        ArgValue::Ptr(offsets),
        ArgValue::Ptr(work),
        codes.arg(),
        scales.arg(),
        bias.map_or(ArgValue::ABSENT, |bias| bias.arg()),
        y.arg(),
        act_div.arg(),
        n.arg(),
        k.arg(),
        stated(op, experts)?.arg(),
        inter.arg(),
        limit.arg(),
        alpha.arg(),
        ArgValue::Ptr(table.at()),
    ];
    ctx.fire(op, fire, &args)?;
    Ok(true)
}

/// The stages of `moe_select_nvfp4_w4a4`'s ring, its route groups a CTA, and a
/// stage's bytes: the slice's routes' 64 code bytes and eight scales, 256
/// rows' 64 code bytes.
#[cfg(feature = "cuda")]
const W4A4_STAGES: u32 = 3;
#[cfg(feature = "cuda")]
const W4A4_GROUPS: u32 = 2;
#[cfg(feature = "cuda")]
const W4A4_STAGE: u32 = W4A4_GROUPS * 64 * (64 + 8) + 256 * 64;

/// A routed NVFP4 select of a release that quantizes its rows to NVFP4
/// (W4A4), on sm_120a's block-scaled mma.sync: `x`'s rows so quantized in
/// stream scratch under the experts' global, then `moe_select_nvfp4_w4a4` over
/// each expert's 64-route slices, `scales` row-major e4m3 a 16 codes and
/// `tensor_scales` an f32 a row. `Ok(false)` where the kernel does not take
/// the fire (`kernel.moe.nvfp4_w4a4_from`).
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn select_nvfp4_w4a4(
    ctx: &Ctx,
    x: Tensor,
    codes: Tensor,
    scales: Tensor,
    tensor_scales: Tensor,
    input_scales: Tensor,
    routes: Tensor,
    y: &mut Tensor,
    table: ExpertTable,
) -> Result<bool, Error> {
    const OP: &str = "linear.moe_select_nvfp4_w4a4";
    let from = ctx.tuning().nvfp4_w4a4_from();
    if from == 0
        || routes.rows * routes.width < from
        || x.dtype != Dtype::Bf16
        || y.dtype != Dtype::Bf16
        || x.width == 0
        || !x.width.is_multiple_of(128)
        || !crate::kernels_cuda::jit::cache::features().warp_block_scale
        || !ctx.smem_fits(W4A4_STAGES * W4A4_STAGE)
    {
        return Ok(false);
    }
    let fan = &selected(OP, x, routes, y)?;
    let (rows, kw) = (x.rows as usize, x.width as usize);
    let xq = ctx.scratch_stream(OP, "linear.nvfp4_w4a4_x", rows * kw / 2)? as u64;
    let xs = ctx.scratch_stream(OP, "linear.nvfp4_w4a4_xs", rows * (kw / 16))? as u64;
    let lanes = u32::try_from(rows * (kw / 16)).map_err(|_| refuse(OP, "too many rows"))?;
    ctx.fire(
        OP,
        Fire::at(kernel(
            SELECT_FP4_SM120,
            "::pie::linear::quantize_rows_nvfp4",
        ))
        .apply(Launch::grid([lanes.div_ceil(128), 1, 1], [128, 1, 1])),
        &[
            x.arg(),
            input_scales.arg(),
            ArgValue::Ptr(xq),
            ArgValue::Ptr(xs),
            stated(OP, x.rows)?.arg(),
            stated(OP, x.width)?.arg(),
        ],
    )?;
    let experts = codes.rows.clamp(1, EXPERT_CAP);
    let k = stated(OP, x.width)?;
    let n = stated(OP, nonzero(OP, "N, the bank's output width", y.width)?)?;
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
        fan,
        experts,
        64 * W4A4_GROUPS,
        true,
        if KEEP_NEXT.with(core::cell::Cell::get) {
            Share::Keep
        } else {
            Share::Take
        },
    )?;
    let table = stage_misses(
        ctx,
        OP,
        offsets,
        experts,
        64 * W4A4_GROUPS,
        fan.route_count,
        table,
    )?;
    let tiles = y.width.div_ceil(256);
    let fire = Fire::at(kernel(
        SELECT_FP4_SM120,
        &format!("::pie::linear::moe_select_nvfp4_w4a4<{W4A4_STAGES}, {W4A4_GROUPS}>"),
    ))
    .apply(
        Launch::grid(
            if act_div == 1 {
                [tiles, work_cap, 1]
            } else {
                [work_cap, tiles, 1]
            },
            [256 * W4A4_GROUPS, 1, 1],
        )
        .smem(W4A4_STAGES * W4A4_STAGE),
    );
    let args = [
        ArgValue::Ptr(xq),
        ArgValue::Ptr(xs),
        ArgValue::Ptr(order),
        ArgValue::Ptr(offsets),
        ArgValue::Ptr(work),
        codes.arg(),
        scales.arg(),
        tensor_scales.arg(),
        input_scales.arg(),
        y.arg(),
        act_div.arg(),
        n.arg(),
        k.arg(),
        stated(OP, experts)?.arg(),
        ArgValue::Ptr(table.at()),
    ];
    ctx.fire(OP, fire, &args)?;
    Ok(true)
}

/// `moe_select_mxfp4_w4a8_tma`'s shared memory: three stages of a slice's 128
/// routes and 256 rows (32 KiB), their barriers, and the 1024 alignment.
#[cfg(feature = "cuda")]
const W4A8_TMA_SMEM: u32 = 3 * 32768 + 64 + 1024;

/// [`select_mxfp4_w4a8`] on TMA: `x`'s rows quantized in route order (each
/// expert's slice one box of them), the bank's codes and those rows in
/// tensor maps.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn select_mxfp4_w4a8_tma(
    ctx: &Ctx,
    x: Tensor,
    codes: Tensor,
    scales: Tensor,
    routes: Tensor,
    y: &mut Tensor,
    gran: u32,
    fan: &Selected,
    table: ExpertTable,
) -> Result<bool, Error> {
    use crate::kernels_cuda::linear::gemm_sm100::{Map, encode};
    use cudarc::driver::sys as dr;
    const OP: &str = "linear.moe_select_mxfp4_w4a8";
    let experts = codes.rows.clamp(1, EXPERT_CAP);
    let k = stated(OP, x.width)?;
    let n = stated(OP, nonzero(OP, "N, the bank's output width", y.width)?)?;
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
        fan,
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
    let (count, kw) = (fan.route_count as usize, x.width as usize);
    let ws = ctx.tuning().mxfp4_w4a8_ws()
        && x.width.is_multiple_of(256)
        && y.width.is_multiple_of(8)
        && ctx.smem_fits(W4A8_TMA_SMEM);
    let xq = ctx.scratch_stream(OP, "linear.mxfp4_w4a8_x", count * kw)? as u64;
    let xe = ctx.scratch_stream(OP, "linear.mxfp4_w4a8_xe", count * (kw / 32))? as u64;
    let lanes = u32::try_from(count * kw / 8).map_err(|_| refuse(OP, "too many rows"))?;
    ctx.fire(
        OP,
        Fire::at(kernel(
            SELECT_FP4_SM120,
            &format!("::pie::linear::quantize_rows_mxfp8_routed<{gran}, {ws}>"),
        ))
        .apply(Launch::grid([lanes.div_ceil(128), 1, 1], [128, 1, 1])),
        &[
            x.arg(),
            ArgValue::Ptr(order),
            ArgValue::Ptr(offsets),
            ArgValue::Ptr(xq),
            ArgValue::Ptr(xe),
            stated(OP, fan.route_count)?.arg(),
            k.arg(),
            act_div.arg(),
            stated(OP, experts)?.arg(),
        ],
    )?;
    let map_x = encode(Map {
        ptr: xq,
        ty: dr::CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_UINT8,
        dims: [x.width, fan.route_count, 0],
        strides: [u64::from(x.width), 0],
        boxes: [128, 128, 1],
        swizzle: dr::CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B,
    })?;
    // The codes map spans the contiguous bank, or a located table's window
    // (the engine states one only where every entry is whole code rows past
    // it). Any other table's codes are read through its entries, held or
    // streamed: no map of them is read, and the routes' stands in.
    let windowed = table.located && table.window != (0, 0);
    let tabled = table.tabled() && !windowed;
    let (w_base, w_rows) = if windowed {
        let rows = table.window.1 / u64::from(x.width / 2);
        let rows =
            u32::try_from(rows).map_err(|_| refuse(OP, format!("a window of {rows} code rows")))?;
        (table.window.0, rows)
    } else {
        (codes.ptr, experts * y.width)
    };
    let map_w = if tabled {
        map_x
    } else {
        encode(Map {
            ptr: w_base,
            ty: dr::CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_UINT8,
            dims: [x.width / 2, w_rows, 0],
            strides: [u64::from(x.width / 2), 0],
            boxes: [64, 128, 1],
            swizzle: dr::CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_64B,
        })?
    };
    let tiles = y.width.div_ceil(256);
    // Persistent: a CTA a multiprocessor over the (row tile, slice) jobs.
    let sms = ctx.multiprocessors().unwrap_or(1).max(1);
    let fire = if ws {
        Fire::at(kernel(
            SELECT_FP4_SM120,
            &format!("::pie::linear::moe_select_mxfp4_w4a8_ws<3, {tabled}>"),
        ))
        .apply(Launch::grid([sms.min(tiles * work_cap), 1, 1], [384, 1, 1]).smem(W4A8_TMA_SMEM))
    } else {
        Fire::at(kernel(
            SELECT_FP4_SM120,
            &format!("::pie::linear::moe_select_mxfp4_w4a8_tma<0, 3, {tabled}>"),
        ))
        .apply(Launch::grid([tiles, work_cap, 1], [512, 1, 1]).smem(W4A8_TMA_SMEM))
    };
    let map = ArgValue::of::<[u64; 16]>;
    let args = [
        map(&map_x),
        map(&map_w),
        ArgValue::Ptr(xe),
        ArgValue::Ptr(order),
        ArgValue::Ptr(offsets),
        ArgValue::Ptr(work),
        scales.arg(),
        ArgValue::ABSENT,
        y.arg(),
        act_div.arg(),
        n.arg(),
        k.arg(),
        stated(OP, experts)?.arg(),
        n.arg(),
        0.0f32.arg(),
        0.0f32.arg(),
        ArgValue::Ptr(table.at()),
        w_base.arg(),
        codes.arg(),
    ];
    ctx.fire(OP, fire, &args)?;
    Ok(true)
}

/// Whether [`select_mxfp4_atoms`] takes a fire of `routes` over `x`'s
/// width (asked before its activations are read back for it).
#[cfg(feature = "cuda")]
#[must_use]
pub fn select_mxfp4_atoms_takes(ctx: &Ctx, routes: Tensor, x: Tensor) -> bool {
    let t = ctx.tuning();
    let count = routes.rows * routes.width;
    t.mxfp4_cvt()
        && crate::kernels_cuda::linear::gemm_sm100::supported()
        && t.mxfp4_a8_from() <= count
        && count <= t.mxfp4_a8_until()
        && x.width > 0
        && x.width.is_multiple_of(32)
}

/// A routed mxfp4 select with tcgen05-atom scales (a W4A8 bank) on the
/// e2m1-convert register-dequant kernel, against bf16 activations.
/// `Ok(false)` where the kernel does not take the fire.
#[cfg(feature = "cuda")]
pub fn select_mxfp4_atoms(
    ctx: &Ctx,
    x: Tensor,
    codes: Tensor,
    atoms: u64,
    routes: Tensor,
    y: &mut Tensor,
    table: ExpertTable,
) -> Result<bool, Error> {
    const OP: &str = "linear.moe_select_mxfp4_atoms";
    let fan = selected(OP, x, routes, y)?;
    if !(select_mxfp4_atoms_takes(ctx, routes, x) && y.dtype == Dtype::Bf16 && !table.streams()) {
        return Ok(false);
    }
    let scales = Tensor::new(atoms, codes.rows, 0, Dtype::U8);
    select_mxfp4_mma(
        ctx, OP, x, codes, scales, None, routes, y, &fan, None, None, true, table,
    )?;
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn matmul_select_mxfp4(
    ctx: &Ctx,
    op: &'static str,
    x: Tensor,
    codes: Tensor,
    scales: Tensor,
    bias: Option<Tensor>,
    routes: Tensor,
    y: &mut Tensor,
    seat: GroupSeat,
    table: ExpertTable,
) -> Result<(), Error> {
    const MXFP4_BLOCK: u32 = 32;

    let t = dtype_dispatch!(op, x.dtype, { Bf16 => "::pie::bf16", F16 => "::pie::f16", F32 => "float" });
    debug_assert_eq!(codes.dtype, Dtype::U8, "an mxfp4 bank's codes are u8");
    debug_assert_eq!(scales.dtype, Dtype::U8, "an mxfp4 bank's scales are u8");
    debug_assert!(
        bias.is_none_or(|bias| bias.dtype == x.dtype),
        "the expert bias rides the activation's dtype"
    );
    let fan = selected(op, x, routes, y)?;
    #[cfg(feature = "cuda")]
    if mxfp4_mma_worth(ctx, x, y, seat, &fan, codes.rows, table) {
        return select_mxfp4_mma(
            ctx, op, x, codes, scales, bias, routes, y, &fan, None, None, false, table,
        );
    }
    // The grouped tcgen05 GEMM reads no table yet.
    #[cfg(feature = "cuda")]
    if !seat.streams()
        && !table.tabled()
        && tc5_worth(
            ctx,
            x,
            (Dtype::Bf16, codes.rows),
            y,
            ExpertTable::RESIDENT,
            routes.rows,
            fan.route_count,
        )
    {
        use crate::kernels_cuda::linear::gemm_sm100;
        return select_tc5(
            ctx,
            op,
            x,
            gemm_sm100::Operand::scaled(codes.ptr, gemm_sm100::Elem::E2m1, scales.ptr, MXFP4_BLOCK),
            codes.rows,
            routes,
            y,
            gemm_sm100::Epilogue {
                bias: bias.map_or(0, |b| b.ptr),
                ..gemm_sm100::Epilogue::STORE
            },
        );
    }
    if x.width == 0 || !x.width.is_multiple_of(MXFP4_BLOCK) {
        return Err(refuse(
            op,
            format!(
                "K is {}, not a whole number of {MXFP4_BLOCK}-code mxfp4 blocks",
                x.width
            ),
        ));
    }
    let k = stated(op, x.width)?;
    let n = stated(op, nonzero(op, "N, the bank's output width", y.width)?)?;
    let act_div = if fan.by_token { fan.top_k } else { 1 };

    let experts = codes.rows.clamp(1, EXPERT_CAP);
    // Grouping pays once an expert serves more than
    // `kernel.moe.mxfp4_grouped_reuse` routes on average.
    if fan.route_count > ctx.tuning().mxfp4_grouped_reuse() * experts
        && ctx.tuning().mxfp4_grouped()
    {
        let RouteOrder {
            order,
            offsets,
            work,
            work_cap,
        } = route_order(ctx, op, routes, &fan, experts)?;
        let table = stage_misses(
            ctx,
            op,
            offsets,
            experts,
            WMMA_ROUTES,
            fan.route_count,
            table,
        )?;
        let wmma = x.dtype == Dtype::Bf16 && ctx.tuning().mxfp4_wmma();
        let entry = if wmma {
            "::pie::linear::moe_matmul_select_mxfp4_wmma".to_string()
        } else {
            format!("::pie::linear::moe_matmul_select_mxfp4_grouped<{t}>")
        };
        let mut args = vec![x.arg(), ArgValue::Ptr(order), ArgValue::Ptr(offsets)];
        if wmma {
            args.push(ArgValue::Ptr(work));
        }
        args.extend([
            codes.arg(),
            scales.arg(),
            bias.map_or(ArgValue::ABSENT, |bias| bias.arg()),
            y.arg(),
            act_div.arg(),
            n.arg(),
            k.arg(),
            stated(op, experts)?.arg(),
            ArgValue::Ptr(seat.cell),
            ArgValue::Ptr(seat.hits),
            ArgValue::Ptr(table.at()),
        ]);
        return ctx.fire(
            op,
            Fire::at(kernel(if wmma { SELECT_SM80 } else { SELECT }, &entry)).apply(Launch::grid(
                [
                    if wmma { work_cap } else { experts },
                    y.width.div_ceil(GROUPED_TILE_N),
                    1,
                ],
                [GROUPED_BLOCK, 1, 1],
            )),
            &args,
        );
    }
    select_mxfp4_routed(
        ctx,
        op,
        t,
        x,
        Some(routes),
        codes,
        scales,
        bias,
        y,
        seat,
        table,
        fan.route_count,
        fan.top_k,
        act_div,
    )
}

/// An MXFP4 bank's per-route launch: each route's expert against its row, or,
/// with no routes, one expert against every row (the dense product).
#[allow(clippy::too_many_arguments)]
pub(crate) fn select_mxfp4_routed(
    ctx: &Ctx,
    op: &'static str,
    t: &str,
    x: Tensor,
    routes: Option<Tensor>,
    codes: Tensor,
    scales: Tensor,
    bias: Option<Tensor>,
    y: &mut Tensor,
    seat: GroupSeat,
    table: ExpertTable,
    route_count: u32,
    top_k: i32,
    act_div: i32,
) -> Result<(), Error> {
    const ROWS_PER_WARP: u32 = 4;
    const DECODE_BLOCK: u32 = 128;
    // A lean select (`kernel.moe.mxfp4_select_lean`) runs blocks of two warps;
    // its headroom, and the converts' reads, are of 16-bit rows.
    let wide = x.dtype == Dtype::F32;
    let lean = !wide && ctx.tuning().mxfp4_select_lean();
    let block = if lean { 2 * WARP } else { DECODE_BLOCK };
    let tile = (block / WARP) * ROWS_PER_WARP;
    // The tcgen05 Blackwells widen the codes with their e2m1 converts: the
    // same bits at fewer ALU slots a code.
    #[cfg(feature = "cuda")]
    let cvt = (!lean
        && !wide
        && ctx.tuning().mxfp4_cvt()
        && crate::kernels_cuda::linear::gemm_sm100::supported())
    .then_some(SELECT_FP4_SM100);
    #[cfg(not(feature = "cuda"))]
    let cvt: Option<&'static str> = None;
    let (file, entry) = if let Some(file) = cvt {
        (
            file,
            format!("::pie::linear::moe_matmul_select_mxfp4_cvt<{t}, {ROWS_PER_WARP}>"),
        )
    } else {
        (
            SELECT,
            format!(
                "::pie::linear::moe_matmul_select_mxfp4<{t}, ::pie::i32({ROWS_PER_WARP}){}>",
                if lean { ", true" } else { "" }
            ),
        )
    };
    ctx.fire(
        op,
        Fire::at(kernel(file, &entry)).apply(Launch::grid(
            [route_count, y.width.div_ceil(tile), 1],
            [block, 1, 1],
        )),
        &[
            x.arg(),
            routes.map_or(ArgValue::ABSENT, |routes| routes.arg()),
            codes.arg(),
            scales.arg(),
            bias.map_or(ArgValue::ABSENT, |bias| bias.arg()),
            y.arg(),
            top_k.arg(),
            act_div.arg(),
            stated(op, y.width)?.arg(),
            stated(op, x.width)?.arg(),
            ArgValue::Ptr(seat.cell),
            ArgValue::Ptr(seat.hits),
            ctx.stage(),
            ArgValue::Ptr(table.at()),
        ],
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn matmul_select_mlxu4(
    ctx: &Ctx,
    op: &'static str,
    x: Tensor,
    codes: Tensor,
    scales: Tensor,
    offset: OffsetKind,
    biases: Option<Tensor>,
    factor: Dtype,
    routes: Tensor,
    y: &mut Tensor,
    seat: GroupSeat,
    table: ExpertTable,
) -> Result<(), Error> {
    const ROWS_PER_WARP: u32 = 4;

    const DECODE_BLOCK: u32 = 128;

    let t = dtype_dispatch!(op, x.dtype, { Bf16 => "::pie::bf16", F16 => "::pie::f16", F32 => "float" });
    let f = dtype_dispatch!(op, factor, { Bf16 => "::pie::bf16", F16 => "::pie::f16" });
    debug_assert_eq!(
        scales.dtype,
        Dtype::U8,
        "a packed bank's planes bind as bytes"
    );
    // The offset's constant is named here, where a launch's scan reads it.
    let (biases, axis) = match (offset, biases) {
        (OffsetKind::Post, Some(biases)) => (Some(biases), "::pie::linear::kOffPost"),
        (OffsetKind::PreConst, None) => (None, "::pie::linear::kOffPreConst"),
        (offset, biases) => {
            return Err(refuse(
                op,
                format!(
                    "a routed affine select reads a post offset beside its factors or the \
                     codes' midpoint, and this bank states {offset:?} with {} offset plane",
                    if biases.is_some() { "an" } else { "no" }
                ),
            ));
        }
    };
    let fan = selected(op, x, routes, y)?;
    // A 4-bit bank of bf16 factor pairs on the grouped tcgen05 GEMM.
    #[cfg(feature = "cuda")]
    if let Some(biases) = biases
        && factor == Dtype::Bf16
        && let Some(group) = affine_u4_group(x, codes, scales, y.width)
        && !seat.streams()
        && !table.tabled()
        && tc5_worth(
            ctx,
            x,
            (Dtype::Bf16, codes.rows),
            y,
            ExpertTable::RESIDENT,
            routes.rows,
            fan.route_count,
        )
    {
        use crate::kernels_cuda::linear::gemm_sm100;
        return select_tc5(
            ctx,
            op,
            x,
            gemm_sm100::Operand::affine(codes.ptr, scales.ptr, biases.ptr, group),
            codes.rows,
            routes,
            y,
            gemm_sm100::Epilogue::STORE,
        );
    }
    let k = stated(op, nonzero(op, "K, the bank's contracted width", x.width)?)?;
    let n = stated(op, nonzero(op, "N, the bank's output width", y.width)?)?;
    let elems = u64::from(x.width) * u64::from(y.width);
    let code_bits = u64::from(codes.width) * 8;
    let bits: u32 = match code_bits {
        b if b == elems * 8 => 8,
        b if b == elems * 4 => 4,
        b if b == elems * 2 => 2,
        _ => {
            return Err(refuse(
                op,
                format!(
                    "a {}-byte expert code row stores {elems} codes at neither two, four nor eight bits",
                    codes.width
                ),
            ));
        }
    };
    let factor_bytes = u64::from(scales.width);
    let groups_per_row = if factor_bytes > 0 && factor_bytes % (2 * u64::from(y.width)) == 0 {
        factor_bytes / (2 * u64::from(y.width))
    } else {
        0
    };
    let group = if groups_per_row > 0 && u64::from(x.width) % groups_per_row == 0 {
        u64::from(x.width) / groups_per_row
    } else {
        0
    };
    let group = u32::try_from(group).unwrap_or(0);
    if !matches!(group, 32 | 64 | 128) || !group.is_multiple_of(32 / bits) {
        return Err(refuse(
            op,
            format!(
                "{groups_per_row} factors over a {}-wide row is not a 32-, 64- or 128-code affine group",
                x.width
            ),
        ));
    }
    let tile = (DECODE_BLOCK / WARP) * ROWS_PER_WARP;
    let act_div = if fan.by_token { fan.top_k } else { 1 };

    let experts = codes.rows.clamp(1, EXPERT_CAP);
    let tuning = ctx.tuning();
    if tuning.affine_grouped()
        && fan.route_count > tuning.affine_grouped_reuse().saturating_mul(experts)
    {
        let RouteOrder {
            order,
            offsets,
            work,
            work_cap,
        } = route_order(ctx, op, routes, &fan, experts)?;
        let table = stage_misses(
            ctx,
            op,
            offsets,
            experts,
            WMMA_ROUTES,
            fan.route_count,
            table,
        )?;
        // The WMMA kernel widens a quad of code words (four u32s) under one
        // factor: a group of fewer codes (2-bit codes in groups of 32) takes
        // the CUDA-core kernel.
        // It reads bf16 factor pairs, the post-offset form.
        let wmma = x.dtype == Dtype::Bf16
            && offset == OffsetKind::Post
            && factor == Dtype::Bf16
            && tuning.affine_wmma()
            && group.is_multiple_of(128 / bits);
        let entry = if wmma {
            format!(
                "::pie::linear::moe_matmul_select_mlxu4_wmma<::pie::i32({bits}), ::pie::i32({group})>"
            )
        } else {
            format!(
                "::pie::linear::moe_matmul_select_mlxu4_grouped<{t}, ::pie::i32({bits}), \
                 ::pie::i32({group}), {axis}, {f}>"
            )
        };
        let mut args = vec![x.arg(), ArgValue::Ptr(order), ArgValue::Ptr(offsets)];
        if wmma {
            args.push(ArgValue::Ptr(work));
        }
        args.extend([
            codes.arg(),
            scales.arg(),
            biases.map_or(ArgValue::Ptr(0), |b| b.arg()),
            y.arg(),
            act_div.arg(),
            n.arg(),
            k.arg(),
            stated(op, experts)?.arg(),
            ArgValue::Ptr(seat.cell),
            ArgValue::Ptr(seat.hits),
            ArgValue::Ptr(table.at()),
        ]);
        return ctx.fire(
            op,
            Fire::at(kernel(if wmma { SELECT_SM80 } else { SELECT }, &entry)).apply(Launch::grid(
                [
                    if wmma { work_cap } else { experts },
                    y.width.div_ceil(GROUPED_TILE_N),
                    1,
                ],
                [GROUPED_BLOCK, 1, 1],
            )),
            &args,
        );
    }
    ctx.fire(
        op,
        Fire::at(kernel(SELECT, &format!(
                "::pie::linear::moe_matmul_select_mlxu4<{t}, ::pie::i32({bits}), ::pie::i32({group}), \
                 ::pie::i32({ROWS_PER_WARP}), {axis}, {f}>"
            )))
        .apply(Launch::grid(
            [fan.route_count, y.width.div_ceil(tile), 1],
            [DECODE_BLOCK, 1, 1],
        )),
        &[
            x.arg(),
            routes.arg(),
            codes.arg(),
            scales.arg(),
            biases.map_or(ArgValue::Ptr(0), |b| b.arg()),
            y.arg(),
            fan.top_k.arg(),
            act_div.arg(),
            n.arg(),
            k.arg(),
            ArgValue::Ptr(seat.cell),
            ArgValue::Ptr(seat.hits),
            ctx.stage(),
            ArgValue::Ptr(table.at()),
        ],
    )
}

// NVFP4 selects read at bf16 (W4A16): see `crate::kernels_cuda::linear::dequant`'s
// nvfp4 planes for the layout.

const NVFP4_WARP: u32 = 32;

const NVFP4_ROWS_PER_WARP: u32 = 4;

const NVFP4_DECODE_BLOCK: u32 = 128;

/// The grouped arm's K tile.
const NVFP4_TILE_K: u32 = 128;

/// The routed product: `y[route] = x[route or its token] · W[routes[route]]ᵀ`.
#[allow(clippy::too_many_arguments)]
pub fn select_nvfp4(
    ctx: &Ctx,
    x: Tensor,
    codes: Tensor,
    scales: Tensor,
    tensor_scales: Tensor,
    routes: Tensor,
    y: &mut Tensor,
    seat: GroupSeat,
    table: ExpertTable,
) -> Result<(), Error> {
    const OP: &str = "linear.indexed_matmul";
    let t = dtype_dispatch!(OP, x.dtype, { Bf16 => "::pie::bf16", F16 => "::pie::f16", F32 => "float" });
    let fan = selected(OP, x, routes, y)?;
    let Planes { n, k } = planes(OP, codes, scales, tensor_scales, y.width, x.width)?;
    // A narrow fire on the register-dequant MMA kernel where the profile
    // says; a launch that fails falls to the arms below.
    #[cfg(feature = "cuda")]
    if !seat.streams()
        && matches!(
            crate::kernels_cuda::linear::moe::select_nvfp4_mma(
                ctx,
                OP,
                x,
                codes,
                scales,
                tensor_scales,
                routes,
                y,
                table,
            ),
            Ok(true)
        )
    {
        return Ok(());
    }
    // On the grouped tcgen05 GEMM (W4A16), the tensor scale a row in its
    // epilogue.
    #[cfg(feature = "cuda")]
    if !seat.streams()
        && !table.tabled()
        && k.is_multiple_of(64)
        && crate::kernels_cuda::linear::moe::tc5_worth(
            ctx,
            x,
            (Dtype::Bf16, codes.rows),
            y,
            crate::kernels_cuda::linear::moe::ExpertTable::RESIDENT,
            routes.rows,
            fan.route_count,
        )
    {
        use crate::kernels_cuda::linear::gemm_sm100;
        return crate::kernels_cuda::linear::moe::select_tc5(
            ctx,
            OP,
            x,
            gemm_sm100::Operand::scaled(codes.ptr, gemm_sm100::Elem::E2m1, scales.ptr, 16),
            codes.rows,
            routes,
            y,
            gemm_sm100::Epilogue {
                weight_scale: tensor_scales.ptr,
                ..gemm_sm100::Epilogue::STORE
            },
        );
    }
    nonzero(OP, "N, the bank's output width", n)?;
    let act_div = if fan.by_token { fan.top_k } else { 1 };
    let experts = codes.rows.clamp(1, EXPERT_CAP);
    // Grouping pays once an expert serves more routes than the mxfp4 bank's
    // knob says, the same trade at the same width of code.
    if x.dtype == Dtype::Bf16
        && k.is_multiple_of(NVFP4_TILE_K)
        && ctx.tuning().mxfp4_grouped()
        && fan.route_count > ctx.tuning().mxfp4_grouped_reuse() * experts
    {
        return select_nvfp4_grouped(
            ctx,
            OP,
            x,
            codes,
            scales,
            tensor_scales,
            routes,
            y,
            seat,
            table,
            &fan,
            experts,
        );
    }
    select_nvfp4_routed(
        ctx,
        OP,
        t,
        x,
        Some(routes),
        codes,
        scales,
        tensor_scales,
        y,
        seat,
        table,
        fan.route_count,
        fan.top_k,
        act_div,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn select_nvfp4_grouped(
    ctx: &Ctx,
    op: &'static str,
    x: Tensor,
    codes: Tensor,
    scales: Tensor,
    tensor_scales: Tensor,
    routes: Tensor,
    y: &mut Tensor,
    seat: GroupSeat,
    table: ExpertTable,
    fan: &Selected,
    experts: u32,
) -> Result<(), Error> {
    let RouteOrder {
        order,
        offsets,
        work,
        work_cap,
    } = route_order(ctx, op, routes, fan, experts)?;
    let table = stage_misses(
        ctx,
        op,
        offsets,
        experts,
        WMMA_ROUTES,
        fan.route_count,
        table,
    )?;
    let act_div = if fan.by_token { fan.top_k } else { 1 };
    ctx.fire(
        op,
        Fire::at(kernel(
            SELECT_FP4_SM80,
            "::pie::linear::moe_matmul_select_nvfp4_mma",
        ))
        .apply(Launch::grid(
            [work_cap, y.width.div_ceil(GROUPED_TILE_N), 1],
            [GROUPED_BLOCK, 1, 1],
        )),
        &[
            x.arg(),
            ArgValue::Ptr(order),
            ArgValue::Ptr(offsets),
            ArgValue::Ptr(work),
            codes.arg(),
            scales.arg(),
            tensor_scales.arg(),
            y.arg(),
            act_div.arg(),
            stated(op, y.width)?.arg(),
            stated(op, x.width)?.arg(),
            stated(op, experts)?.arg(),
            ArgValue::Ptr(seat.cell),
            ArgValue::Ptr(seat.hits),
            ArgValue::Ptr(table.at()),
        ],
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn select_nvfp4_routed(
    ctx: &Ctx,
    op: &'static str,
    t: &str,
    x: Tensor,
    routes: Option<Tensor>,
    codes: Tensor,
    scales: Tensor,
    tensor_scales: Tensor,
    y: &mut Tensor,
    seat: GroupSeat,
    table: ExpertTable,
    route_count: u32,
    top_k: i32,
    act_div: i32,
) -> Result<(), Error> {
    // A lean select (`kernel.moe.mxfp4_select_lean`) runs blocks of two warps;
    // its headroom, and the converts' reads, are of 16-bit rows.
    let wide = x.dtype == Dtype::F32;
    let lean = !wide && ctx.tuning().mxfp4_select_lean();
    let block = if lean {
        2 * NVFP4_WARP
    } else {
        NVFP4_DECODE_BLOCK
    };
    let tile = (block / NVFP4_WARP) * NVFP4_ROWS_PER_WARP;
    if route_count == 0 {
        return Ok(());
    }
    // The tcgen05 Blackwells widen the codes with their e2m1 converts, as
    // the MXFP4 select does: the same bits.
    #[cfg(feature = "cuda")]
    let cvt = (!lean
        && !wide
        && ctx.tuning().mxfp4_cvt()
        && crate::kernels_cuda::linear::gemm_sm100::supported())
    .then_some(SELECT_FP4_SM100);
    #[cfg(not(feature = "cuda"))]
    let cvt: Option<&'static str> = None;
    let (file, entry) = if let Some(file) = cvt {
        (
            file,
            format!("::pie::linear::moe_matmul_select_nvfp4_cvt<{t}, {NVFP4_ROWS_PER_WARP}>"),
        )
    } else {
        (
            SELECT,
            format!(
                "::pie::linear::moe_matmul_select_nvfp4<{t}, ::pie::i32({NVFP4_ROWS_PER_WARP}){}>",
                if lean { ", true" } else { "" }
            ),
        )
    };
    ctx.fire(
        op,
        Fire::at(kernel(file, &entry)).apply(Launch::grid(
            [route_count, y.width.div_ceil(tile), 1],
            [block, 1, 1],
        )),
        &[
            x.arg(),
            routes.map_or(ArgValue::ABSENT, |routes| routes.arg()),
            codes.arg(),
            scales.arg(),
            tensor_scales.arg(),
            y.arg(),
            top_k.arg(),
            act_div.arg(),
            stated(op, y.width)?.arg(),
            stated(op, x.width)?.arg(),
            ArgValue::Ptr(seat.cell),
            ArgValue::Ptr(seat.hits),
            if routes.is_some() {
                ctx.stage()
            } else {
                ArgValue::ABSENT
            },
            ArgValue::Ptr(table.at()),
        ],
    )
}
