use crate::kernels_metal::error::Error;

use crate::kernels_metal::encode::{Arg, Ctx, Fire, Grid, dtype_dispatch, nonzero, stated};
use crate::kernels_metal::tensor::Tensor;

const GROUP: u32 = 256;

/// Uncovered fallback for `Linear::IndexedMatmul` over a `Def::Bank(Adapter)`,
/// a plane an adapter, or a page an expert of it.
pub fn bank_select(
    ctx: &Ctx<'_>,
    x: Tensor,
    table: Tensor,
    routes: Tensor,
    y: Tensor,
) -> Result<(), Error> {
    const OP: &str = "linear.indexed_matmul";

    let entry = dtype_dispatch!(OP, x.dtype, {
        Bf16 => "bank_select_bf16",
        F16 => "bank_select_f16",
        F32 => "bank_select_f32",
    });
    let rows = nonzero(OP, "rows", y.rows)?;
    let in_width = nonzero(OP, "in_width", x.width)?;
    let out_width = nonzero(OP, "out_width", y.width)?;
    let experts = nonzero(OP, "experts", table.rows / out_width)?;
    // (`x` is a row a token, or the routed rows themselves)
    let picks = nonzero(OP, "picks", rows / x.rows.max(1))?;

    ctx.fire(
        Fire::at("linear/lora.metal", entry).apply(Grid::of([GROUP, rows, 1], [GROUP, 1, 1])),
        &[
            x.arg(),
            table.arg(),
            routes.arg(),
            y.arg_mut(),
            stated(OP, in_width)?.arg(),
            stated(OP, out_width)?.arg(),
            stated(OP, experts)?.arg(),
            stated(OP, picks)?.arg(),
        ],
    )
}

/// Uncovered fallback for `Gather::Rows` over a `Def::Bank(Adapter)` of one row a
/// page (IA3 / DoRA scale).
pub fn bank_gather(ctx: &Ctx<'_>, table: Tensor, routes: Tensor, y: Tensor) -> Result<(), Error> {
    const OP: &str = "gather.rows";

    let entry = dtype_dispatch!(OP, y.dtype, {
        Bf16 => "bank_gather_bf16",
        F16 => "bank_gather_f16",
        F32 => "bank_gather_f32",
    });
    let rows = nonzero(OP, "rows", y.rows)?;
    let width = nonzero(OP, "width", y.width)?;
    let experts = nonzero(OP, "experts", table.rows)?;

    ctx.fire(
        Fire::at("linear/lora.metal", entry).apply(Grid::of([GROUP, rows, 1], [GROUP, 1, 1])),
        &[
            table.arg(),
            routes.arg(),
            y.arg_mut(),
            stated(OP, width)?.arg(),
            stated(OP, experts)?.arg(),
        ],
    )
}
