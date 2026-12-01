//! Expert-parallel dispatch and combine on HIP: `kernels_cuda::collective`'s
//! `dispatch.rs` and `combine.rs` over `kernels/rocm/collective/{dispatch,combine}.hip`,
//! the same parameters field for field. CDNA's 64-lane wavefronts run the
//! kernels' 32-lane warps as half-waves (`prim/peer.hip`'s `ballot32`).

use crate::kernels_cuda::error::Error;

use crate::kernels_cuda::jit::{ArgValue, Ctx, Fire, Launch, aligned16, kernel, refuse};
use crate::kernels_cuda::tensor::Tensor;
use dtype::Dtype;

/// A launch of `grid` blocks of `block` threads, no dynamic shared memory.
const fn grid(grid: [u32; 3], block: [u32; 3]) -> Launch {
    Launch {
        grid,
        block,
        smem: 0,
    }
}


const DISPATCH: &str = "collective/dispatch.hip";

pub(super) const DISPATCH_KERNELS: [(&str, &str); 3] = [
    (DISPATCH, "::pie::collective::dispatch_count"),
    (DISPATCH, "::pie::collective::dispatch_send"),
    (DISPATCH, "::pie::collective::dispatch_settle"),
];

/// `peer::kMaxRanks`.
pub const EP_MAX_RANKS: u32 = 8;

/// Bytes of one rank's EP signal block (`peer::Signals`, then the inbox at
/// `kInboxAt` and the count's ticket), zeroed when the group opens and never
/// cleared after.
pub const EP_SIGNAL_BYTES: u64 = 4096;

/// `kCountThreads`: a count block's chunk of tokens.
const COUNT_THREADS: u32 = 1024;

/// `kSendThreads`: a warp a destination.
const SEND_THREADS: u32 = 32 * EP_MAX_RANKS;

/// A rank's view of an expert-parallel group whose ranks map one another's
/// memory: every rank's EP signal block, in rank order, and this rank's
/// scratch for a dispatch of up to `scratch_tokens` tokens
/// ([`ep_scratch_bytes`]). Every rank fires every dispatch and combine, in
/// the same order. Nothing here allocates: a rank's allocation between two
/// ranks' launches could wait on a peer spinning for the rank that waits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ep {
    pub rank: u32,
    pub world: u32,
    pub signals: [u64; EP_MAX_RANKS as usize],
    pub scratch: u64,
    pub scratch_tokens: u32,
}

/// Bytes of a rank's dispatch scratch for `tokens` tokens in a group of
/// `world`: where its rows start on each rank, where each chunk's start
/// among them, then each token's row in its chunk's on each.
#[must_use]
pub const fn ep_scratch_bytes(tokens: u32, world: u32) -> u64 {
    (1 + chunks(tokens) as u64) * EP_MAX_RANKS as u64 * 4 + tokens as u64 * world as u64 * 4
}

/// The count's blocks for `tokens`: one even for none, to meet the ranks.
const fn chunks(tokens: u32) -> u32 {
    if tokens == 0 {
        1
    } else {
        tokens.div_ceil(COUNT_THREADS)
    }
}

/// Where each logical expert lives: `[experts][stride]` i32 on the device,
/// a replica count (1 or more), then that many physical slots, each
/// `rank * slots + local slot`. A route picks its replica by (rank, token,
/// route), so one placement lays the same rows on any rank count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placement {
    pub table: u64,
    pub stride: u32,
    pub experts: u32,
    pub slots: u32,
    /// `slots` u32 each local slot's received rows are added into, every
    /// dispatch, until the group reads them; 0 for none.
    pub loads: u64,
}

/// One rank's landing buffers, which every peer writes into: `world * T`
/// rows (`T` the tokens every rank brings), each a token's row, its routes
/// as this rank's local slots (-1 for a route held elsewhere), their
/// weights, and `src_rank * T + t`. Rows past those received are padding,
/// with `origin` and every `local` -1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Landing {
    pub rows: Tensor,
    pub local: Tensor,
    pub row_weights: Option<Tensor>,
    pub origin: Tensor,
}

/// This rank's tokens: rows, their routes (`[rows, top_k]` i32 logical
/// experts) and, where the experts consume them, the routes' weights; and
/// `step`, the tokens every rank of the step agrees on (its bucket), at
/// least `x`'s rows. Under an armed window the window says which are live;
/// otherwise `x`'s rows are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tokens {
    pub x: Tensor,
    pub routes: Tensor,
    pub weights: Option<Tensor>,
    pub step: u32,
}

/// `pie::collective::DispatchParams`, field for field.
#[repr(C)]
struct Params {
    x: u64,
    routes: u64,
    weights: u64,
    win: u64,
    place: u64,
    pos: u64,
    base: u64,
    offs: u64,
    counts: u64,
    loads: u64,
    rows: [u64; EP_MAX_RANKS as usize],
    local: [u64; EP_MAX_RANKS as usize],
    row_weights: [u64; EP_MAX_RANKS as usize],
    origin: [u64; EP_MAX_RANKS as usize],
    group: [u64; EP_MAX_RANKS as usize],
    self_signals: u64,
    rank: i32,
    ranks: i32,
    tokens: i32,
    live: i32,
    packs: i32,
    top_k: i32,
    experts: i32,
    slots: i32,
    stride: i32,
}

/// Sends this rank's live `Tokens` (under the armed window) to the ranks
/// holding their routes' experts, into each one's [`Landing`], and counts
/// the rows this rank received per local slot into `counts` (`slots` i32).
/// `landing` is every rank's, in rank order.
pub fn dispatch(
    ctx: &Ctx,
    ep: &Ep,
    place: Placement,
    Tokens {
        x,
        routes,
        weights,
        step,
    }: Tokens,
    landing: &[Landing],
    counts: &mut Tensor,
) -> Result<(), Error> {
    const OP: &str = "collective.dispatch";
    let (world, tokens, top_k) = (ep.world, step, routes.width);
    if x.rows > step {
        return Err(refuse(OP, "more rows than the step's tokens"));
    }
    if !(1..=EP_MAX_RANKS).contains(&world) || ep.rank >= world || landing.len() != world as usize {
        return Err(refuse(
            OP,
            "the group is 1 to 8 ranks, each with its landing",
        ));
    }
    let row = u64::from(x.width) * x.dtype.bytes_ceil();
    if !aligned16(x.ptr) || !row.is_multiple_of(16) || row == 0 {
        return Err(refuse(OP, "a token row is whole 16-byte packs"));
    }
    if routes.dtype != Dtype::I32 || routes.rows != x.rows || !(1..=32).contains(&top_k) {
        return Err(refuse(OP, "the routes are i32 [rows, 1..=32]"));
    }
    if weights.is_some_and(|w| w.dtype != Dtype::F32 || w.rows != x.rows || w.width != top_k) {
        return Err(refuse(OP, "the weights are f32 [rows, top_k]"));
    }
    if place.slots == 0 || place.stride < 2 {
        return Err(refuse(
            OP,
            "a placement holds slots and at least one replica",
        ));
    }
    if counts.dtype != Dtype::I32 || counts.elements() != u64::from(place.slots) {
        return Err(refuse(OP, "the counts are one i32 a local slot"));
    }
    let cap = world
        .checked_mul(tokens)
        .filter(|c| i32::try_from(u64::from(*c) * u64::from(top_k)).is_ok())
        .ok_or_else(|| refuse(OP, "the landing rows past i32"))?;
    for l in landing {
        let fits = l.rows.dtype == x.dtype
            && l.rows.rows == cap
            && l.rows.width == x.width
            && aligned16(l.rows.ptr)
            && l.local.dtype == Dtype::I32
            && l.local.rows == cap
            && l.local.width == top_k
            && l.origin.dtype == Dtype::I32
            && l.origin.elements() == u64::from(cap)
            && l.row_weights.is_some() == weights.is_some()
            && l.row_weights
                .is_none_or(|w| w.dtype == Dtype::F32 && w.rows == cap && w.width == top_k);
        if !fits {
            return Err(refuse(
                OP,
                "a landing is [world * tokens] rows of the token, routes, weights and origin",
            ));
        }
    }

    if tokens > ep.scratch_tokens {
        return Err(refuse(
            OP,
            "more tokens than the rank's dispatch scratch holds",
        ));
    }
    let offs = ep.scratch;
    let base = offs + u64::from(EP_MAX_RANKS) * 4;
    let pos = base + u64::from(chunks(tokens)) * u64::from(EP_MAX_RANKS) * 4;
    let by_rank = |f: &dyn Fn(&Landing) -> u64| {
        let mut out = [0u64; EP_MAX_RANKS as usize];
        for (o, l) in out.iter_mut().zip(landing) {
            *o = f(l);
        }
        out
    };
    let params = Params {
        x: x.ptr,
        routes: routes.ptr,
        weights: weights.map_or(0, |w| w.ptr),
        win: match ctx.stage() {
            ArgValue::Ptr(p) => p,
            _ => 0,
        },
        place: place.table,
        pos,
        base,
        offs,
        counts: counts.ptr,
        loads: place.loads,
        rows: by_rank(&|l| l.rows.ptr),
        local: by_rank(&|l| l.local.ptr),
        row_weights: by_rank(&|l| l.row_weights.map_or(0, |w| w.ptr)),
        origin: by_rank(&|l| l.origin.ptr),
        group: ep.signals,
        self_signals: ep.signals[ep.rank as usize],
        rank: ep.rank as i32,
        ranks: world as i32,
        tokens: tokens as i32,
        live: x.rows as i32,
        packs: (row / 16) as i32,
        top_k: top_k as i32,
        experts: place.experts as i32,
        slots: place.slots as i32,
        stride: place.stride as i32,
    };
    let one = grid([1, 1, 1], [COUNT_THREADS, 1, 1]);
    ctx.fire(
        OP,
        Fire::at(kernel(DISPATCH, DISPATCH_KERNELS[0].1))
            .apply(grid([chunks(tokens), 1, 1], [COUNT_THREADS, 1, 1])),
        &[ArgValue::of(&params)],
    )?;
    if tokens > 0 {
        ctx.fire(
            OP,
            Fire::at(kernel(DISPATCH, DISPATCH_KERNELS[1].1)).apply(grid(
                [tokens.min(send_blocks(ctx)), 1, 1],
                [SEND_THREADS, 1, 1],
            )),
            &[ArgValue::of(&params)],
        )?;
    }
    ctx.fire(
        OP,
        Fire::at(kernel(DISPATCH, DISPATCH_KERNELS[2].1)).apply(one),
        &[ArgValue::of(&params)],
    )
}



const COMBINE: &str = "collective/combine.hip";

pub(super) const COMBINE_KERNELS: [(&str, &str); 2] = [
    (COMBINE, "::pie::collective::combine_send"),
    (COMBINE, "::pie::collective::combine_settle"),
];

/// `kSendWarps`.
const SEND_WARPS: u32 = 8;

/// Send blocks (of 256 threads) a multiprocessor: each strides over its
/// rows, so a thread waits on its stores' fence once.
const SEND_BLOCKS_PER_SM: u32 = 4;

/// `pie::collective::CombineParams`, field for field.
#[repr(C)]
struct CombineParams {
    y: u64,
    origin: u64,
    local: u64,
    routed: [u64; EP_MAX_RANKS as usize],
    group: [u64; EP_MAX_RANKS as usize],
    self_signals: u64,
    rank: i32,
    ranks: i32,
    tokens: i32,
    packs: i32,
    top_k: i32,
}

/// Sends the expert outputs `y` (`[world * T * top_k, W]`, a row per
/// landed route) back to the ranks and tokens `landing` (this rank's, from
/// the dispatch) says they came from: route j of token t lands at row
/// `t * top_k + j` of its rank's `routed`. `routed` is every rank's
/// `[T * top_k, W]`, in rank order.
pub fn combine(
    ctx: &Ctx,
    ep: &Ep,
    landing: &Landing,
    y: Tensor,
    routed: &[Tensor],
) -> Result<(), Error> {
    const OP: &str = "collective.combine";
    let world = ep.world;
    if !(1..=EP_MAX_RANKS).contains(&world) || ep.rank >= world || routed.len() != world as usize {
        return Err(refuse(
            OP,
            "the group is 1 to 8 ranks, each with its routed rows",
        ));
    }
    let (cap, top_k) = (landing.local.rows, landing.local.width);
    if !cap.is_multiple_of(world) {
        return Err(refuse(OP, "a landing is world * tokens rows"));
    }
    let tokens = cap / world;
    let row = u64::from(y.width) * y.dtype.bytes_ceil();
    if !aligned16(y.ptr) || !row.is_multiple_of(16) || row == 0 {
        return Err(refuse(OP, "an output row is whole 16-byte packs"));
    }
    if y.rows != cap * top_k {
        return Err(refuse(OP, "the outputs are a row per landed route"));
    }
    let fits = |r: &Tensor| {
        r.dtype == y.dtype && r.width == y.width && r.rows == tokens * top_k && aligned16(r.ptr)
    };
    if !routed.iter().all(fits) {
        return Err(refuse(
            OP,
            "every rank's routed rows are [tokens * top_k, W] of the outputs",
        ));
    }
    let mut each = [0u64; EP_MAX_RANKS as usize];
    for (o, r) in each.iter_mut().zip(routed) {
        *o = r.ptr;
    }
    let params = CombineParams {
        y: y.ptr,
        origin: landing.origin.ptr,
        local: landing.local.ptr,
        routed: each,
        group: ep.signals,
        self_signals: ep.signals[ep.rank as usize],
        rank: ep.rank as i32,
        ranks: world as i32,
        tokens: tokens as i32,
        packs: (row / 16) as i32,
        top_k: top_k as i32,
    };
    if cap > 0 {
        ctx.fire(
            OP,
            Fire::at(kernel(COMBINE, COMBINE_KERNELS[0].1)).apply(grid(
                [cap.div_ceil(SEND_WARPS).min(send_blocks(ctx)), 1, 1],
                [32 * SEND_WARPS, 1, 1],
            )),
            &[ArgValue::of(&params)],
        )?;
    }
    ctx.fire(
        OP,
        Fire::at(kernel(COMBINE, COMBINE_KERNELS[1].1)).apply(grid([1, 1, 1], [32, 1, 1])),
        &[ArgValue::of(&params)],
    )
}

/// The blocks a send kernel strides with on `ctx`'s device.
fn send_blocks(ctx: &Ctx) -> u32 {
    ctx.multiprocessors("collective.ep").unwrap_or(304) * SEND_BLOCKS_PER_SM
}
