use crate::encode::Arg;
use crate::error::Error;

use crate::encode::Ctx;
use crate::tensor::Tensor;

pub fn all_reduce(_ctx: &Ctx<'_>, _buf: Tensor) -> Result<(), Error> {
    Err(Error::Unsupported {
        op: "collective.all_reduce",
    })
}

pub fn all_gather(_ctx: &Ctx<'_>, _x: Tensor, _y: Tensor) -> Result<(), Error> {
    Err(Error::Unsupported {
        op: "collective.all_gather",
    })
}

pub fn reduce_scatter(_ctx: &Ctx<'_>, _x: Tensor, _y: Tensor) -> Result<(), Error> {
    Err(Error::Unsupported {
        op: "collective.reduce_scatter",
    })
}

/// A tensor-parallel exchange's slots, as one group binds them for one
/// exchange: every rank's slot, `world` of them `stride` elements apart, in
/// rank order (engine-metal's `tp`).
#[derive(Clone, Copy, Debug)]
pub struct TpSlots {
    /// Every rank's slots, bound from the exchange's parity, in `x`'s dtype.
    pub slots: Tensor,
    /// This rank's own slot within them.
    pub own: Tensor,
    pub world: u32,
    /// Elements from one rank's slot to the next.
    pub stride: u32,
}

fn tp_entry(op: &'static str, kind: &str, dtype: ::dtype::Dtype) -> Result<&'static str, Error> {
    use ::dtype::Dtype;
    Ok(match (kind, dtype) {
        ("copy", Dtype::Bf16) => "tp_copy_bfloat16",
        ("copy", Dtype::F16) => "tp_copy_float16",
        ("copy", Dtype::F32) => "tp_copy_float32",
        ("copy", Dtype::U32) => "tp_copy_uint32",
        ("gather", Dtype::U32) => "tp_gather_uint32",
        ("sum", Dtype::Bf16) => "tp_sum_bfloat16",
        ("sum", Dtype::F16) => "tp_sum_float16",
        ("sum", Dtype::F32) => "tp_sum_float32",
        ("gather_rows", Dtype::Bf16) => "tp_gather_rows_bfloat16",
        ("gather_rows", Dtype::F16) => "tp_gather_rows_float16",
        ("gather_rows", Dtype::F32) => "tp_gather_rows_float32",
        ("gather", Dtype::Bf16) => "tp_gather_bfloat16",
        ("gather", Dtype::F16) => "tp_gather_float16",
        ("gather", Dtype::F32) => "tp_gather_float32",
        (_, other) => return Err(Error::DtypeUnsupported { op, dtype: other }),
    })
}

fn elems(t: Tensor) -> u32 {
    t.rows.saturating_mul(t.width)
}

fn grid1(n: u32) -> crate::encode::Grid {
    crate::encode::Grid::of([n.max(1), 1, 1], [256.min(n.max(1)), 1, 1])
}

/// Writes `x` into this rank's slot: the half of an exchange before its
/// split.
pub fn tp_publish(ctx: &Ctx<'_>, x: Tensor, slots: TpSlots) -> Result<(), Error> {
    const OP: &str = "collective.tp_publish";
    let n = elems(x);
    if n > slots.stride {
        return Err(crate::encode::refuse(
            OP,
            format!("{n} elements past a {}-element slot", slots.stride),
        ));
    }
    ctx.fire(
        crate::encode::Fire::at("tp/exchange.metal", tp_entry(OP, "copy", x.dtype)?)
            .apply(grid1(n)),
        &[x.arg(), slots.own.arg_mut(), n.arg()],
    )
}

/// A chunk of `rows` rows of every rank's `width`-wide operand, side by
/// side in each row of `out` from row `row0`: a column-split value
/// gathered whole (an all-gather's second half where `out` is as many rows
/// as the operand and `world` times as wide).
pub fn tp_gather_rows(
    ctx: &Ctx<'_>,
    slots: TpSlots,
    rows: u32,
    width: u32,
    row0: u32,
    out: Tensor,
) -> Result<(), Error> {
    const OP: &str = "collective.tp_gather_rows";
    ctx.fire(
        crate::encode::Fire::at("tp/exchange.metal", tp_entry(OP, "gather_rows", out.dtype)?)
            .apply(crate::encode::Grid::of(
                [width.max(1), rows.max(1), slots.world],
                [256.min(width.max(1)), 1, 1],
            )),
        &[
            slots.slots.arg(),
            out.arg_mut(),
            width.arg(),
            slots.world.arg(),
            slots.stride.arg(),
            row0.arg(),
        ],
    )
}

/// `n` elements of `src` (a slot) into `out`, bit for bit: a broadcast's
/// second half, from the root's slot.
pub fn tp_take(ctx: &Ctx<'_>, src: Tensor, n: u32, out: Tensor) -> Result<(), Error> {
    const OP: &str = "collective.tp_take";
    ctx.fire(
        crate::encode::Fire::at("tp/exchange.metal", tp_entry(OP, "copy", out.dtype)?)
            .apply(grid1(n)),
        &[src.arg(), out.arg_mut(), n.arg()],
    )
}

/// `out = sum over ranks of their slots` (an all-reduce's second half), or
/// with `offset` this rank's share of it (a reduce-scatter's).
pub fn tp_sum(ctx: &Ctx<'_>, slots: TpSlots, offset: u32, out: Tensor) -> Result<(), Error> {
    const OP: &str = "collective.tp_sum";
    let n = elems(out);
    ctx.fire(
        crate::encode::Fire::at("tp/exchange.metal", tp_entry(OP, "sum", out.dtype)?)
            .apply(grid1(n)),
        &[
            slots.slots.arg(),
            out.arg_mut(),
            n.arg(),
            slots.world.arg(),
            slots.stride.arg(),
            offset.arg(),
        ],
    )
}

/// A chunk of `n` elements of every rank's operand into `out`, rank after
/// rank: rank r's operand of `total` elements lies at `r * total` of `out`,
/// the chunk at `offset` within it (an all-gather's second half).
pub fn tp_gather(
    ctx: &Ctx<'_>,
    slots: TpSlots,
    n: u32,
    total: u32,
    offset: u32,
    out: Tensor,
) -> Result<(), Error> {
    const OP: &str = "collective.tp_gather";
    ctx.fire(
        crate::encode::Fire::at("tp/exchange.metal", tp_entry(OP, "gather", out.dtype)?).apply(
            crate::encode::Grid::of([n.max(1), slots.world, 1], [256.min(n.max(1)), 1, 1]),
        ),
        &[
            slots.slots.arg(),
            out.arg_mut(),
            n.arg(),
            slots.world.arg(),
            slots.stride.arg(),
            total.arg(),
            offset.arg(),
        ],
    )
}
