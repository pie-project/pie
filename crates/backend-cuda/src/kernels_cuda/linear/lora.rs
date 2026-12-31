//! Host-only: launchers for `kernels/cuda/linear/lora.cu` (its correction is
//! `kernels/cuda/linear/linear.poem`'s `fused.lora_shrink_expand`): uncovered
//! `Def::Bank(Adapter)` `Linear::IndexedMatmul` (`bank_select`) and
//! `Gather::Rows` (`bank_gather`) reference floor kernels.

use crate::kernels_cuda::error::Error;

use crate::kernels_cuda::jit::{Arg, Ctx, Fire, Launch, dtype_dispatch, kernel, nonzero, stated};
use crate::kernels_cuda::tensor::Tensor;

const LORA: &str = "linear/lora.cu";

const BLOCK: u32 = 256;

#[derive(Debug, Clone, Copy)]
pub struct Segments {
    pub list: Tensor,
    pub count: u32,
    pub cap: u32,
    pub max_rows: u32,
}

/// The experts a bank's plane holds a page of, and the rows routed a token:
/// `routes` names a page for each of the `rows` landed.
fn pages(op: &'static str, experts: u32, routes: Tensor, rows: u32) -> Result<(i32, i32), Error> {
    let fan = nonzero(op, "routes a row", routes.width)?;
    debug_assert_eq!(routes.rows * fan, rows, "`{op}` lands a row a route");
    Ok((
        stated(op, nonzero(op, "experts", experts)?)?,
        stated(op, fan)?,
    ))
}

/// Uncovered fallback for `Linear::IndexedMatmul` over a `Def::Bank(Adapter)`,
/// a plane an adapter, or a page an expert of it.
pub fn bank_select(
    ctx: &Ctx,
    x: Tensor,
    bank: Tensor,
    routes: Tensor,
    y_out: &mut Tensor,
) -> Result<(), Error> {
    const OP: &str = "linear.indexed_matmul";
    let t = dtype_dispatch!(OP, x.dtype, {
        Bf16 => "::pie::bf16",
        F16 => "::pie::f16",
        F32 => "float"
    });
    let rows = nonzero(OP, "rows", y_out.rows)?;
    let in_width = nonzero(OP, "input width", x.width)?;
    let out_width = nonzero(OP, "output width", y_out.width)?;
    let in_i = stated(OP, in_width)?;
    let out_i = stated(OP, out_width)?;
    let (experts, fan) = pages(OP, bank.rows / out_width, routes, rows)?;
    // (`x` is a row a token, or the routed rows themselves)
    let picks = nonzero(OP, "picks", rows / x.rows.max(1))?;
    ctx.fire(
        OP,
        Fire::at(kernel(LORA, &format!("::pie::linear::bank_select<{t}>"))).apply(Launch::grid(
            [out_width.div_ceil(BLOCK).saturating_mul(rows), 1, 1],
            [BLOCK, 1, 1],
        )),
        &[
            routes.arg(),
            x.arg(),
            bank.arg(),
            y_out.arg(),
            in_i.arg(),
            out_i.arg(),
            experts.arg(),
            fan.arg(),
            stated(OP, picks)?.arg(),
            ctx.stage(),
        ],
    )
}

/// Uncovered fallback for `Gather::Rows` over a `Def::Bank(Adapter)` of one row a page.
pub fn bank_gather(
    ctx: &Ctx,
    bank: Tensor,
    routes: Tensor,
    y_out: &mut Tensor,
) -> Result<(), Error> {
    const OP: &str = "gather.rows";
    let t = dtype_dispatch!(OP, y_out.dtype, {
        Bf16 => "::pie::bf16",
        F16 => "::pie::f16",
        F32 => "float"
    });
    let rows = nonzero(OP, "rows", y_out.rows)?;
    let width = nonzero(OP, "width", y_out.width)?;
    let width_i = stated(OP, width)?;
    let (experts, fan) = pages(OP, bank.rows, routes, rows)?;
    ctx.fire(
        OP,
        Fire::at(kernel(LORA, &format!("::pie::linear::bank_gather<{t}>"))).apply(Launch::grid(
            [width.div_ceil(BLOCK).saturating_mul(rows), 1, 1],
            [BLOCK, 1, 1],
        )),
        &[
            routes.arg(),
            bank.arg(),
            y_out.arg(),
            width_i.arg(),
            experts.arg(),
            fan.arg(),
            ctx.stage(),
        ],
    )
}
