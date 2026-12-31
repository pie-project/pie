//! Host-only: route-order, hit-tally, and SM100 fused gate helpers for
//! `kernels/cuda/linear/moe/route.cu` (standalone `linear.moe_route` /
//! `linear.group_routes` are owned on CUDA by `kernels/cuda/linear/linear.poem`).

use super::*;
use crate::kernels_cuda::error::Error;
use crate::kernels_cuda::jit::{Arg, ArgValue, Ctx, Fire, Launch, kernel, stated};
use crate::kernels_cuda::tensor::Tensor;
use dtype::Dtype;

#[derive(Clone, Copy)]
pub(crate) struct RouteOrder {
    pub(crate) order: u64,
    pub(crate) offsets: u64,
    pub(crate) work: u64,
    pub(crate) work_cap: u32,
}

/// The slab a route order lays.
pub(crate) const ORDER: &str = "moe_route_order";

/// The fewest routes any select slices an expert's routes by: the grouped
/// mma.sync kernel's one 8-row block (`8 * nb`); every other leg's slice
/// is wider. The narrowest slice spells the most work items.
pub(crate) const NARROWEST_SLICE: u32 = 8;

/// Where a route order of `route_count` routes over `experts`, sliced by
/// `slice`, keeps its expert offsets and its work items (in i32 words), and
/// how many work items it holds at most: an expert's items are its whole
/// slices and at most one part slice (at decode widths the grid is the
/// routes', not the bank's).
fn order_words(route_count: u32, experts: u32, slice: u32) -> (usize, usize, u32) {
    let offsets_at = (route_count as usize).next_multiple_of(64);
    let work_cap = route_count.div_ceil(slice) + experts.min(route_count);
    let work_at = (offsets_at + experts as usize + 3).next_multiple_of(64);
    (offsets_at, work_at, work_cap)
}

/// The bytes of [`ORDER`] a route order of `route_count` routes over
/// `experts`, sliced by `slice`, lays: the routes' order, the experts'
/// offsets, then the work items.
pub(crate) fn route_order_bytes(route_count: u32, experts: u32, slice: u32) -> u64 {
    let (_, work_at, work_cap) = order_words(route_count, experts, slice);
    ((work_at + work_cap as usize) * core::mem::size_of::<i32>()) as u64
}

/// The route order a routed product of `route_count` routes over a bank of
/// `experts` lays ([`ORDER`]), one a region, at the narrowest slice a
/// select leg takes. A bank whose experts the trace does not spell (0: a
/// quantized one's planes) is priced at the most a select reads.
#[must_use]
pub(crate) fn stated_route_order(
    route_count: u32,
    experts: u32,
) -> Vec<(&'static str, u64, crate::dispatch::Laid)> {
    let experts = match experts {
        0 => super::EXPERT_CAP,
        experts => experts.min(super::EXPERT_CAP),
    };
    vec![(
        ORDER,
        route_order_bytes(route_count, experts, NARROWEST_SLICE),
        crate::dispatch::Laid::Region,
    )]
}

pub(crate) fn route_order(
    ctx: &Ctx,
    op: &'static str,
    routes: Tensor,
    fan: &Selected,
    experts: u32,
) -> Result<RouteOrder, Error> {
    route_order_sliced(ctx, op, routes, fan, experts, WMMA_ROUTES, false, Share::No)
}

/// Whether a route order is kept for, or taken from, the select beside it.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Share {
    No,
    /// A GLU select's order, kept for the down select that follows it.
    Keep,
    /// The down select: the kept order of the same routes, if it is the last
    /// one laid.
    Take,
}

/// What a route order was laid for: the same routes tensor in the same
/// window, stream, bank and slice.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct OrderKey {
    stream: usize,
    routes: u64,
    rows: u32,
    cols: u32,
    stage: u64,
    experts: u32,
    slice: u32,
    count: u32,
}

std::thread_local! {
    /// The last route order laid on this thread, when a GLU select (or one
    /// in [`keeping_order`]) laid it for its down select. Any other order laid clears it: they share the
    /// scratch.
    static KEPT_ORDER: core::cell::Cell<Option<(OrderKey, RouteOrder)>> =
        const { core::cell::Cell::new(None) };
    /// Inside [`keeping_order`]: the select keeps its order, whatever it
    /// lands.
    pub(super) static KEEP_NEXT: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
}

/// Runs `f` with its select keeping the route order it lays, for the next
/// select of the same routes, which takes the order rather than lay it again.
pub fn keeping_order<R>(f: impl FnOnce() -> R) -> R {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            KEEP_NEXT.with(|k| k.set(self.0));
        }
    }
    let _reset = Reset(KEEP_NEXT.with(|k| k.replace(true)));
    f()
}

/// [`route_order`] with each work item `slice` routes of one expert; with
/// `scan`, its walks over the experts run as block scans
/// (`moe_route_order_scan`) instead of on one thread.
#[allow(clippy::too_many_arguments)]
pub(super) fn route_order_sliced(
    ctx: &Ctx,
    op: &'static str,
    routes: Tensor,
    fan: &Selected,
    experts: u32,
    slice: u32,
    scan: bool,
    share: Share,
) -> Result<RouteOrder, Error> {
    const ORDER_BLOCK: u32 = 1024;
    let key = OrderKey {
        stream: ctx.stream().addr(),
        routes: routes.ptr,
        rows: routes.rows,
        cols: routes.width,
        stage: match ctx.stage() {
            ArgValue::Ptr(p) => p,
            _ => u64::MAX,
        },
        experts,
        slice,
        count: fan.route_count,
    };
    let kept = KEPT_ORDER.with(|k| k.take());
    // A select reading the routes' own rows (a down select) takes the order
    // the select of the same routes before it kept; one reading the tokens'
    // rows (an up select) lays its own, and keeps it for the down select
    // after it even where its activation runs apart (an unfused GLU).
    if share == Share::Take
        && !fan.by_token
        && let Some((was, order)) = kept
        && was == key
    {
        return Ok(order);
    }
    let keep = share == Share::Keep || (share == Share::Take && fan.by_token);
    if slice < NARROWEST_SLICE {
        return Err(crate::kernels_cuda::jit::refuse(
            op,
            format!(
                "a route order sliced by {slice} routes spells more work items than the \
                 {NARROWEST_SLICE}-route slice its load priced"
            ),
        ));
    }
    let (offsets_at, work_at, work_cap) = order_words(fan.route_count, experts, slice);
    let order = ctx.scratch(
        op,
        ORDER,
        route_order_bytes(fan.route_count, experts, slice) as usize,
    )? as usize as u64;
    let offsets = order + (offsets_at * core::mem::size_of::<i32>()) as u64;
    let work = order + (work_at * core::mem::size_of::<i32>()) as u64;
    ctx.fire(
        op,
        if scan {
            Fire::at(kernel(ROUTE, "::pie::linear::moe_route_order_scan"))
        } else {
            Fire::at(kernel(ROUTE, "::pie::linear::moe_route_order"))
        }
        .apply(
            Launch::grid([1, 1, 1], [ORDER_BLOCK, 1, 1])
                .smem(2 * (experts + 1) * 4)
                .programmatic(ctx.tuning().pdl() && scan),
        ),
        &[
            routes.arg(),
            ArgValue::Ptr(order),
            ArgValue::Ptr(offsets),
            ArgValue::Ptr(work),
            stated(op, work_cap)?.arg(),
            slice.arg(),
            fan.top_k.arg(),
            stated(op, fan.route_count)?.arg(),
            stated(op, experts)?.arg(),
            ctx.stage(),
        ],
    )?;
    let laid = RouteOrder {
        order,
        offsets,
        work,
        work_cap,
    };
    if keep {
        KEPT_ORDER.with(|k| k.set(Some((key, laid))));
    }
    Ok(laid)
}

/// Adds each expert's routes of this fire to its u32 of `hits`: the weight
/// cache's use record for a bank whose selects count none themselves (the
/// packed banks').
#[cfg(feature = "cuda")]
pub fn note_routes(
    ctx: &Ctx,
    op: &'static str,
    routes: Tensor,
    experts: u32,
    hits: u64,
) -> Result<(), Error> {
    const TALLY_ROUTES: u32 = 2048;
    let count = routes.rows.checked_mul(routes.width).unwrap_or(0);
    if hits == 0 || count == 0 || experts == 0 {
        return Ok(());
    }
    ctx.fire(
        op,
        Fire::at(kernel(ROUTE, "::pie::linear::route_count_tally"))
            .apply(Launch::flat(count.div_ceil(TALLY_ROUTES) * BLOCK, BLOCK).smem(8 * experts)),
        &[
            routes.arg(),
            stated(op, count)?.arg(),
            stated(op, routes.width)?.arg(),
            ctx.stage(),
            stated(op, experts)?.arg(),
            ArgValue::Ptr(hits),
        ],
    )
}

/// `pie::linear::StagePlanes`, field for field.
#[cfg(feature = "cuda")]
#[repr(C)]
struct StagePlanes {
    offset: [u32; 4],
    bytes: [u32; 4],
}

/// The bytes a block of `moe_stage_misses` copies.
#[cfg(feature = "cuda")]
const STAGE_PIECE: u32 = 64 * 1024;

/// The table a select reads whose experts' routes go in slices of `slice`,
/// each slice reading its expert again: `table`, or, where it streams and the
/// experts average half a slice at least, the fire's own, in which each
/// expert that is missed and has more than one slice names a copy laid by
/// `moe_stage_misses` in the staging slots, as far as they go. `offsets` are
/// the route order's.
#[cfg(feature = "cuda")]
pub(super) fn stage_misses(
    ctx: &Ctx,
    op: &'static str,
    offsets: u64,
    experts: u32,
    slice: u32,
    routes: u32,
    table: ExpertTable,
) -> Result<ExpertTable, Error> {
    let stage = table.stage;
    if !table.streams()
        || stage.slots == 0
        || stage.stream != ctx.owner().addr()
        || 2 * routes.div_ceil(experts) < slice
    {
        return Ok(table);
    }
    let bytes: u32 = stage.planes.iter().map(|&(_, bytes)| bytes).sum();
    let planes = StagePlanes {
        offset: stage.planes.map(|(offset, _)| offset),
        bytes: stage.planes.map(|(_, bytes)| bytes),
    };
    // The first block writes the table; the rest take the experts' pieces.
    let blocks = 1 + experts.min(routes / slice) * bytes.div_ceil(STAGE_PIECE);
    ctx.fire(
        op,
        Fire::at(kernel(ROUTE, "::pie::linear::moe_stage_misses"))
            .apply(Launch::grid([blocks, 1, 1], [BLOCK, 1, 1])),
        &[
            ArgValue::Ptr(offsets),
            ArgValue::Ptr(table.at()),
            ArgValue::Ptr(stage.slots),
            ArgValue::Ptr(stage.table),
            ArgValue::Ptr(stage.pool.0),
            ArgValue::Ptr(stage.pool.1),
            stated(op, experts)?.arg(),
            stated(op, stage.entries)?.arg(),
            stated(op, slice)?.arg(),
            ArgValue::of(&planes),
        ],
    )?;
    Ok(ExpertTable {
        table: stage.table,
        ..table
    })
}

/// Nothing streams into a select where no CUDA kernel runs.
#[cfg(not(feature = "cuda"))]
pub(super) const fn stage_misses(
    _: &Ctx,
    _: &'static str,
    _: u64,
    _: u32,
    _: u32,
    _: u32,
    table: ExpertTable,
) -> Result<ExpertTable, Error> {
    Ok(table)
}

/// How a fused gate ([`gate`]) scores its router's logits.
#[derive(Clone, Copy, Debug)]
pub enum GateScore {
    Softmax {
        gain: Option<Tensor>,
    },
    Sigmoid {
        bias: Option<Tensor>,
        renormalize: bool,
        scaling: f32,
    },
    SqrtSoftplus {
        bias: Tensor,
        renormalize: bool,
        scaling: f32,
    },
}

/// A fused gate: the router's product `x . router^T` landing at `logits`
/// (bf16 for `linear.matmul`, f32 for `linear.matmul_f32`), then
/// `experts` routed to `top_k` a row as `score` says.
#[derive(Clone, Copy, Debug)]
pub struct Gate {
    pub experts: u32,
    pub top_k: u32,
    pub logits: Dtype,
    pub score: GateScore,
}

/// `pie::linear::gate_tc5::Params`, field for field.
#[cfg(feature = "cuda")]
#[repr(C)]
struct GateParams {
    bias: u64,
    gain: u64,
    routes: u64,
    weights: u64,
    win: u64,
    rows: i32,
    k: i32,
    experts: i32,
    top_k: i32,
    renormalize: i32,
    scaling: f32,
}

/// The CTAs a cluster splits the router's K over: B200 seats one cluster of
/// 16 one-block SMs a GPC.
#[cfg(feature = "cuda")]
const GATE_SPLIT: u32 = 16;

/// The token blocks (clusters of [`GATE_SPLIT`]) a fused gate launches at
/// most before it widens its block: past four, B200 seats them in waves.
#[cfg(feature = "cuda")]
const GATE_BLOCKS: u32 = 4;

/// The token blocks the gate takes (an MMA's N), narrowest first.
#[cfg(feature = "cuda")]
const GATE_BN: [u32; 4] = [16, 32, 64, 128];

/// The most experts a gate holds: four 128-lane accumulators.
#[cfg(feature = "cuda")]
const GATE_MAX_EXPERTS: u32 = 512;

/// The most picks a gate lands: a lane each.
#[cfg(feature = "cuda")]
const GATE_MAX_TOP_K: u32 = 32;

/// The ring's bytes a CTA, its partials' too: past them the barriers and
/// the alignment, under the 227 KiB a block opts into.
#[cfg(feature = "cuda")]
const GATE_RING: u32 = 200 * 1024;

/// A gate CTA's threads: a loader warp, an MMA warp, four epilogue warps
/// and two that stage the experts' bias; all eight score and rank.
#[cfg(feature = "cuda")]
const GATE_THREADS: u32 = 256;

/// The head before a gate CTA's ring: its barriers and TMEM slot, then the
/// experts' bias or gain.
#[cfg(feature = "cuda")]
const GATE_HEAD: u32 = 1024 + GATE_MAX_EXPERTS * 4;

/// The partials a gate CTA of a split of `split` ranks lands for the
/// tokens it ranks, then their keys and scores
/// (`pie::linear::gate_tc5::recv_bytes`).
#[cfg(feature = "cuda")]
const fn gate_recv(groups: u32, bn: u32, split: u32) -> u32 {
    (split + 2) * bn.div_ceil(split) * groups * 128 * 4
}

/// The dynamic shared memory a gate CTA takes with its partials beside its
/// ring (`pie::linear::gate_tc5::kRoom`); past it they land over the ring.
#[cfg(feature = "cuda")]
const GATE_ROOM: u32 = 224 * 1024;

/// `pie::linear::gate_tc5::smem_bytes`: the 1024-byte alignment, the head,
/// the ring and the partials beside it where they fit, else over it.
#[cfg(feature = "cuda")]
const fn gate_smem(groups: u32, bn: u32, split: u32, stages: u32) -> u32 {
    let ring = stages * (groups * 128 * 128 + bn * 128);
    let recv = gate_recv(groups, bn, split);
    if 1024 + GATE_HEAD + ring + recv <= GATE_ROOM {
        1024 + GATE_HEAD + ring + recv
    } else {
        1024 + GATE_HEAD + if ring > recv { ring } else { recv }
    }
}

/// The router's product and its top-k in one tcgen05 launch
/// (`linear/moe/route_sm100.cu`): the routes and weights `matmul` (or
/// `matmul_f32`, as `gate.logits` says) and then `gate.score`'s router
/// land, without the logits. `Ok(false)` where it does not take the fire
/// (not a tcgen05 chip, past `kernel.moe.gate_tc5_until` rows, an operand
/// it does not read, more than 512 experts or 32 picks, a softmax of more
/// than 16): the caller runs the two.
pub fn gate(
    ctx: &Ctx,
    x: Tensor,
    router: Tensor,
    gate: Gate,
    routes: &mut Tensor,
    weights: &mut Tensor,
) -> Result<bool, Error> {
    #[cfg(feature = "cuda")]
    {
        gate_tc5(ctx, x, router, gate, routes, weights)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (ctx, x, router, gate, routes, weights);
        Ok(false)
    }
}

#[cfg(feature = "cuda")]
fn gate_tc5(
    ctx: &Ctx,
    x: Tensor,
    router: Tensor,
    gate: Gate,
    routes: &mut Tensor,
    weights: &mut Tensor,
) -> Result<bool, Error> {
    use crate::kernels_cuda::linear::gemm_sm100::{Map, encode, supported};
    use cudarc::driver::sys as dr;
    const OP: &str = "linear.moe_gate";
    let Gate {
        experts,
        top_k,
        logits,
        score,
    } = gate;
    let rows = x.rows;
    let k = x.width;
    let (code, bias, gain, renormalize, scaling) = match score {
        GateScore::Softmax { gain } => {
            let fits = top_k <= 16
                && logits == Dtype::Bf16
                && gain.is_none_or(|g| g.dtype == Dtype::Bf16 && g.rows * g.width == experts);
            if !fits {
                return Ok(false);
            }
            (0, None, gain, false, 1.0)
        }
        GateScore::Sigmoid {
            bias,
            renormalize,
            scaling,
        } => (1, bias, None, renormalize, scaling),
        GateScore::SqrtSoftplus {
            bias,
            renormalize,
            scaling,
        } => (2, Some(bias), None, renormalize, scaling),
    };
    let takes = supported()
        && rows > 0
        && rows <= ctx.tuning().gate_tc5_until()
        && x.dtype == Dtype::Bf16
        && router.dtype == Dtype::Bf16
        && matches!(logits, Dtype::Bf16 | Dtype::F32)
        && router.rows == experts
        && router.width == k
        && (1..=GATE_MAX_EXPERTS).contains(&experts)
        && (1..=GATE_MAX_TOP_K.min(experts)).contains(&top_k)
        && k > 0
        && k.is_multiple_of(8)
        && x.ptr.is_multiple_of(16)
        && router.ptr.is_multiple_of(16)
        && bias.is_none_or(|b| b.dtype == Dtype::F32 && b.rows * b.width == experts)
        && routes.dtype == Dtype::I32
        && weights.dtype == Dtype::F32
        && routes.rows == rows
        && weights.rows == rows
        && routes.width == top_k
        && weights.width == top_k;
    if !takes {
        return Ok(false);
    }
    let groups = experts.div_ceil(128);
    let nb = k.div_ceil(64);
    let split = GATE_SPLIT.min(nb);
    // The narrowest block that keeps the launch to its clusters; else the
    // widest whose partials the ring holds.
    let fit = |bn: u32| gate_recv(groups, bn, split) <= GATE_RING;
    let widest = GATE_BN.into_iter().rfind(|&bn| fit(bn)).unwrap_or(16);
    let bn = GATE_BN
        .into_iter()
        .find(|&bn| fit(bn) && rows.div_ceil(bn) <= GATE_BLOCKS)
        .unwrap_or(widest);
    let blocks = rows.div_ceil(bn);
    let stage = groups * 128 * 128 + bn * 128;
    let stages = nb.div_ceil(split).min(GATE_RING / stage).max(1);
    let map_w = encode(Map {
        ptr: router.ptr,
        ty: dr::CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        dims: [k, experts, 0],
        strides: [u64::from(k) * 2, 0],
        boxes: [64, 128, 1],
        swizzle: dr::CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B,
    })?;
    let map_x = encode(Map {
        ptr: x.ptr,
        ty: dr::CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        dims: [k, rows, 0],
        strides: [u64::from(k) * 2, 0],
        boxes: [64, bn, 1],
        swizzle: dr::CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B,
    })?;
    let params = GateParams {
        bias: bias.map_or(0, |b| b.ptr),
        gain: gain.map_or(0, |g| g.ptr),
        routes: routes.ptr,
        weights: weights.ptr,
        win: match ctx.stage() {
            ArgValue::Ptr(p) => p,
            _ => 0,
        },
        rows: stated(OP, rows)?,
        k: stated(OP, k)?,
        experts: stated(OP, experts)?,
        top_k: stated(OP, top_k)?,
        renormalize: i32::from(renormalize),
        scaling,
    };
    let round = logits == Dtype::Bf16;
    ctx.fire(
        OP,
        Fire::at(kernel(
            ROUTE_SM100,
            &format!(
                "::pie::linear::moe_gate_tc5<{groups}, {bn}, {split}, {stages}, {code}, {round}>"
            ),
        ))
        .apply(
            Launch::grid([blocks * split, 1, 1], [GATE_THREADS, 1, 1])
                .smem(gate_smem(groups, bn, split, stages))
                .cluster(split)
                .programmatic(ctx.tuning().pdl()),
        ),
        &[
            ArgValue::of(&map_w),
            ArgValue::of(&map_x),
            ArgValue::of(&params),
        ],
    )?;
    Ok(true)
}
