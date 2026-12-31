//! Host-only: route-order, hit-tally, and SM100 fused gate helpers for
//! `kernels/cuda/linear/moe/route.cu` (standalone `linear.moe_route` /
//! `linear.group_routes` are owned on CUDA by `kernels/cuda/linear/linear.poem`).

use super::*;
use crate::kernels_cuda::error::Error;
use crate::kernels_cuda::jit::{Arg, ArgValue, Ctx, Fire, Launch, kernel, stated};
use crate::kernels_cuda::tensor::Tensor;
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
    /// The last route order laid on this thread, when a GLU select laid it for
    /// its down select. Any other order laid clears it: they share the scratch.
    static KEPT_ORDER: core::cell::Cell<Option<(OrderKey, RouteOrder)>> =
        const { core::cell::Cell::new(None) };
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
