//! Mixture-of-experts combines (`linear.moe_combine`, `moe_bias_sum`,
//! `moe_sigmoid_gate_add`) from `kernels/linear/moe/combine.slang`, a pair
//! of elements a lane.

use dtype::Dtype;

use crate::kernels_slang::encode::{
    Arg, Ctx, Fire, Grid, dtype_dispatch, flat_grid, nonzero, refuse, stated,
};
use crate::kernels_slang::error::Error;
use crate::kernels_slang::ssm::RowSpan;
use crate::kernels_slang::tensor::Tensor;

const COMBINE: &str = "linear/moe/combine.slang";

fn route_rows(op: &'static str, width: u32, rows: u32) -> Result<Grid, Error> {
    nonzero(op, "width", width)?;
    nonzero(op, "rows", rows)?;
    let elements = u64::from(width) * u64::from(rows);
    let words = u32::try_from(elements.div_ceil(2))
        .map_err(|_| refuse(op, format!("a {rows} x {width} plane will not launch")))?;
    Ok(flat_grid(words))
}

/// Whether rows from token row `row0` of `y` start at a word: a kernel here
/// lands a bf16 pair a lane.
fn whole_word(op: &'static str, y: Tensor, row0: u32) -> Result<(), Error> {
    if (u64::from(row0) * u64::from(y.width)).is_multiple_of(2) {
        return Ok(());
    }
    Err(refuse(
        op,
        format!(
            "row {row0} of {} columns starts inside a word, and it lands a bf16 pair a lane",
            y.width
        ),
    ))
}

/// Each token row the sum of its routed rows by `weights`: the planes bound
/// whole, their tensors counting the launch's own rows, its first token row
/// `row0`.
pub fn weighted_sum(
    ctx: &Ctx<'_>,
    routed: Tensor,
    weights: Tensor,
    y: Tensor,
    row0: u32,
) -> Result<(), Error> {
    const OP: &str = "linear.weighted_sum";
    let entry =
        dtype_dispatch!(OP, routed.dtype, { Bf16 => "linear_moe_combine_weighted_sum_bf16" });
    debug_assert_eq!(weights.dtype, Dtype::F32, "`{OP}` reads f32 route weights");
    nonzero(OP, "the token rows this fold lands on", y.rows)?;
    if !routed.rows.is_multiple_of(y.rows) {
        return Err(refuse(
            OP,
            format!(
                "the routed rectangle's {} rows do not fold into the {} token rows",
                routed.rows, y.rows
            ),
        ));
    }
    let top_k = routed.rows / y.rows;
    debug_assert_eq!(
        routed.width, y.width,
        "the routed row's width, which the fold does not change"
    );
    debug_assert!(
        weights.rows == y.rows && weights.width == top_k,
        "the weight plane is one weight per route"
    );
    whole_word(OP, y, row0)?;
    let grid = route_rows(OP, y.width, y.rows)?;
    ctx.fire(
        Fire::at(COMBINE, entry).apply(grid),
        &[
            routed.arg(),
            weights.arg(),
            y.arg_mut(),
            stated(OP, y.width)?.arg(),
            stated(OP, y.rows)?.arg(),
            stated(OP, top_k)?.arg(),
            row0.arg(),
        ],
    )
}

/// Each token row of `x` plus its routes' expert biases by `weights`, a row a
/// expert in `bias`: the planes bound whole, their tensors counting the
/// launch's own rows, its first token row `row0`.
pub fn bias_sum(
    ctx: &Ctx<'_>,
    x: Tensor,
    bias: Tensor,
    routes: Tensor,
    weights: Tensor,
    y: Tensor,
    row0: u32,
) -> Result<(), Error> {
    const OP: &str = "linear.moe_bias_sum";
    let entry = dtype_dispatch!(OP, x.dtype, { Bf16 => "linear_moe_combine_bias_sum_bf16" });
    debug_assert_eq!(
        bias.dtype, x.dtype,
        "the expert bias rides the activation's dtype"
    );
    debug_assert_eq!(routes.dtype, Dtype::I32, "`{OP}` walks i32 routes");
    debug_assert_eq!(weights.dtype, Dtype::F32, "`{OP}` reads f32 route weights");
    debug_assert!(
        x.rows == y.rows && x.width == y.width,
        "the token rectangle, which adding a bias does not change"
    );
    debug_assert_eq!(
        bias.width, y.width,
        "the bias bank is one row per expert, the activation's width"
    );
    debug_assert!(
        routes.rows == y.rows && weights.rows == y.rows,
        "a routed plane lands one row per token row"
    );
    debug_assert_eq!(
        routes.width, weights.width,
        "the weight plane is one weight per route"
    );
    let top_k = nonzero(OP, "the routed fan-out", routes.width)?;
    whole_word(OP, y, row0)?;
    let grid = route_rows(OP, y.width, y.rows)?;
    ctx.fire(
        Fire::at(COMBINE, entry).apply(grid),
        &[
            x.arg(),
            bias.arg(),
            routes.arg(),
            weights.arg(),
            y.arg_mut(),
            stated(OP, y.width)?.arg(),
            stated(OP, y.rows)?.arg(),
            stated(OP, top_k)?.arg(),
            row0.arg(),
        ],
    )
}

/// `y = routed + sigmoid(gate) * shared` over the window's rows (`span`) of
/// planes bound whole: a gate is one bf16 value a row, so a window's may
/// start inside a word.
pub fn sigmoid_gate_add(
    ctx: &Ctx<'_>,
    routed: Tensor,
    shared: Tensor,
    gate: Tensor,
    y: Tensor,
    span: RowSpan,
) -> Result<(), Error> {
    const OP: &str = "linear.moe_sigmoid_gate_add";
    if !routed.width.is_multiple_of(2) {
        return Err(refuse(
            OP,
            format!(
                "rows of {} are odd, and it lands a bf16 pair a lane",
                routed.width
            ),
        ));
    }
    let entry =
        dtype_dispatch!(OP, routed.dtype, { Bf16 => "linear_moe_combine_sigmoid_gate_add_bf16" });
    debug_assert_eq!(
        shared.width, routed.width,
        "the shared expert's rectangle is the routed one"
    );
    debug_assert_eq!(
        gate.width, 1,
        "`shared_expert_combine` reads `gate[row]`, so the gate is a column"
    );
    let rows = span.rows(OP, &[routed, shared, gate, y])?;
    let grid = route_rows(OP, routed.width, rows)?;
    ctx.fire(
        Fire::at(COMBINE, entry).apply(grid),
        &[
            routed.arg(),
            shared.arg(),
            gate.arg(),
            y.arg_mut(),
            stated(OP, routed.width)?.arg(),
            stated(OP, rows)?.arg(),
            span.row0.arg(),
        ],
    )
}

/// [`bias_sum`] with the bias bank read through `table` (its origin the
/// table's fourth).
pub fn bias_sum_tabled(
    ctx: &Ctx<'_>,
    x: Tensor,
    table: &super::select::ExpertTable,
    routes: Tensor,
    weights: Tensor,
    y: Tensor,
    row0: u32,
) -> Result<(), Error> {
    const OP: &str = "linear.moe_bias_sum";
    let entry = dtype_dispatch!(OP, x.dtype, { Bf16 => "linear_moe_combine_bias_sum_tabled_bf16" });
    debug_assert_eq!(routes.dtype, Dtype::I32, "`{OP}` walks i32 routes");
    debug_assert_eq!(weights.dtype, Dtype::F32, "`{OP}` reads f32 route weights");
    let top_k = nonzero(OP, "the routed fan-out", routes.width)?;
    whole_word(OP, y, row0)?;
    let grid = route_rows(OP, y.width, y.rows)?;
    let mut args = vec![x.arg(), routes.arg(), weights.arg(), y.arg_mut()];
    args.extend(table.buffers());
    args.push(stated(OP, y.width)?.arg());
    args.push(stated(OP, y.rows)?.arg());
    args.push(stated(OP, top_k)?.arg());
    args.push(row0.arg());
    args.extend(table.place());
    args.push(table.origins[3].arg());
    ctx.fire(Fire::at(COMBINE, entry).apply(grid), &args)
}
