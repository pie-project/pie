use crate::kernels_metal::error::Error;
use dtype::Dtype;

use crate::kernels_metal::encode::{Arg, Ctx, Fire, Grid, dtype_dispatch, nonzero, refuse, stated};
use crate::kernels_metal::tensor::Tensor;

const GROUP: u32 = 256;

const MAX_RANK: u32 = 128;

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
    debug_assert_eq!(y_out.rows, x.rows, "a correction lands one row per input row");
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

/// Uncovered fallback for `Linear::IndexedMatmul` over a 2D `Def::Bank(AdapterBundle)`.
pub fn bank_select(
    ctx: &Ctx<'_>,
    x: Tensor,
    table: Tensor,
    routes: Tensor,
    y: Tensor,
) -> Result<(), Error> {
    const OP: &str = "linear.indexed_matmul";

    let entry = dtype_dispatch!(OP, x.dtype, {
        Bf16 => "lora_bank_select_bf16",
        F16 => "lora_bank_select_f16",
        F32 => "lora_bank_select_f32",
    });
    let rows = nonzero(OP, "rows", x.rows)?;
    let in_width = nonzero(OP, "in_width", x.width)?;
    let out_width = nonzero(OP, "out_width", y.width)?;

    ctx.fire(
        Fire::at("linear/lora.metal", entry).apply(Grid::of([GROUP, rows, 1], [GROUP, 1, 1])),
        &[
            x.arg(),
            table.arg(),
            routes.arg(),
            y.arg_mut(),
            stated(OP, in_width)?.arg(),
            stated(OP, out_width)?.arg(),
        ],
    )
}

/// Uncovered fallback for `Gather::Rows` over a 1D `Def::Bank(AdapterBundle)` (IA3 / DoRA scale).
pub fn bank_gather(
    ctx: &Ctx<'_>,
    table: Tensor,
    routes: Tensor,
    y: Tensor,
) -> Result<(), Error> {
    const OP: &str = "gather.rows";

    let entry = dtype_dispatch!(OP, y.dtype, {
        Bf16 => "lora_bank_gather_bf16",
        F16 => "lora_bank_gather_f16",
        F32 => "lora_bank_gather_f32",
    });
    let rows = nonzero(OP, "rows", y.rows)?;
    let width = nonzero(OP, "width", y.width)?;

    ctx.fire(
        Fire::at("linear/lora.metal", entry).apply(Grid::of([GROUP, rows, 1], [GROUP, 1, 1])),
        &[
            table.arg(),
            routes.arg(),
            y.arg_mut(),
            stated(OP, width)?.arg(),
        ],
    )
}
