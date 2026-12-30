//! The routed rows' combines: the weighted sum, and the sum with a shared
//! expert's row.

#[allow(clippy::wildcard_imports)]
use super::*;

/// Each token's routed rows (already weighted) summed in f32, plus its
/// `shared` row, rounded once.
pub fn sum_add(ctx: &Ctx, routed: Tensor, shared: Tensor, y: &mut Tensor) -> Result<(), Error> {
    const OP: &str = "linear.weighted_sum";
    let t = dtype_dispatch!(OP, routed.dtype, { Bf16 => "::pie::bf16", F16 => "::pie::f16" });
    nonzero(OP, "the token rows this fold lands on", y.rows)?;
    if !routed.rows.is_multiple_of(y.rows) || routed.width != y.width {
        return Err(refuse(
            OP,
            format!(
                "the routed rectangle [{}, {}] does not fold into [{}, {}] token rows",
                routed.rows, routed.width, y.rows, y.width
            ),
        ));
    }
    if shared.rows != y.rows || shared.width != y.width || shared.dtype != routed.dtype {
        return Err(refuse(
            OP,
            "the shared row is not one token row of the routed dtype",
        ));
    }
    let top_k = routed.rows / y.rows;
    let vec = if y.width.is_multiple_of(8)
        && [y.ptr, routed.ptr, shared.ptr]
            .iter()
            .all(|p| p.is_multiple_of(16))
    {
        8
    } else {
        1
    };
    ctx.fire(
        OP,
        Fire::at(kernel(
            FILE,
            &format!("::pie::linear::moe_sum_add<{t}, {vec}>"),
        ))
        .apply(elementwise_rows(OP, y.rows, y.width / vec)?),
        &[
            y.arg(),
            routed.arg(),
            shared.arg(),
            stated(OP, top_k)?.arg(),
            stated(OP, y.width)?.arg(),
            ctx.stage(),
        ],
    )
}

/// `y[n] = Σ_k weights[n][k] · routed[n·top_k + k]`: each token's routed rows
/// summed in f32 by their weights, rounded once.
pub fn weighted_sum(
    ctx: &Ctx,
    routed: Tensor,
    weights: Tensor,
    y: &mut Tensor,
) -> Result<(), Error> {
    const OP: &str = "linear.weighted_sum";
    let t = dtype_dispatch!(OP, routed.dtype, { Bf16 => "::pie::bf16", F16 => "::pie::f16" });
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
    let vec = if y.width.is_multiple_of(8) { 8 } else { 1 };
    ctx.fire(
        OP,
        Fire::at(kernel(
            FILE,
            &format!("::pie::linear::moe_weighted_sum<{t}, {vec}>"),
        ))
        .apply(elementwise_rows(OP, y.rows, y.width / vec)?),
        &[
            y.arg(),
            routed.arg(),
            weights.arg(),
            stated(OP, top_k)?.arg(),
            stated(OP, y.width)?.arg(),
            // No shared expert's row, nor its gate.
            ArgValue::Ptr(0),
            ArgValue::Ptr(0),
            0i32.arg(),
            ctx.stage(),
            ArgValue::Ptr(0),
            routed.arg(),
            stated(OP, routed.width)?.arg(),
        ],
    )
}
