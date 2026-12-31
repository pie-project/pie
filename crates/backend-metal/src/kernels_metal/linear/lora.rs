use crate::kernels_metal::error::Error;
use dtype::Dtype;

use crate::kernels_metal::encode::{Arg, Ctx, Fire, Grid, dtype_dispatch, nonzero, refuse, stated};
use crate::kernels_metal::tensor::Tensor;

const GROUP: u32 = 256;

const MAX_RANK: u32 = 256;

/// `y_out = y_in + scaling * B·(A·x)` for each row routed to an adapter
/// (`routes`, an id a row; below zero: copies `y_in` to `y_out` if distinct).
#[allow(clippy::too_many_arguments)]
pub fn correct(
    ctx: &Ctx<'_>,
    x: Tensor,
    table_a: Tensor,
    table_b: Tensor,
    routes: Tensor,
    y_in: Tensor,
    y_out: Tensor,
    scaling: f32,
    rank: u32,
) -> Result<(), Error> {
    const OP: &str = "fused.lora_shrink_expand";

    let entry = dtype_dispatch!(OP, x.dtype, {
        Bf16 => "lora_correct_bf16",
        F16 => "lora_correct_f16",
        F32 => "lora_correct_f32",
    });
    debug_assert_eq!(routes.dtype, Dtype::I32, "`{OP}` walks i32 adapter ids");
    debug_assert_eq!(
        y_out.rows, x.rows,
        "a correction lands one row per input row"
    );
    debug_assert_eq!(routes.rows, x.rows, "one adapter id per token row");
    debug_assert_eq!(routes.width, 1, "a correction routes one adapter per row");

    let rows = nonzero(OP, "rows", x.rows)?;
    let in_width = nonzero(OP, "the correction's input width", x.width)?;
    let out_width = nonzero(OP, "the correction's output width", y_out.width)?;
    let rank = nonzero(OP, "the adapter bank's rank", rank)?;
    if rank > MAX_RANK {
        return Err(refuse(
            OP,
            format!(
                "the bank's rank is {rank}, above the {MAX_RANK} `linear/lora.metal` \
                 stages the waist in"
            ),
        ));
    }

    ctx.fire(
        Fire::at("linear/lora.metal", entry).apply(Grid::of([GROUP, rows, 1], [GROUP, 1, 1])),
        &[
            x.arg(),
            table_a.arg(),
            table_b.arg(),
            routes.arg(),
            y_in.arg(),
            y_out.arg_mut(),
            scaling.arg(),
            stated(OP, in_width)?.arg(),
            stated(OP, out_width)?.arg(),
            stated(OP, rank)?.arg(),
        ],
    )
}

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
