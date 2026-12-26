use crate::kernels_metal::encode::{Arg, Ctx, Fire, Grid, dtype_dispatch, nonzero, refuse};
use crate::kernels_metal::error::Error;
use crate::kernels_metal::tensor::Tensor;

/// A contraction over the head axis (`Linear::MixHeads`): `y[t, n, d] =
/// sum_h w[n, h] * act[t, h, d]`, `w` stored `[n, h]`, or `[h, n]` when
/// `!w_transposed`.
#[allow(clippy::too_many_arguments)]
pub fn mix_heads(
    ctx: &Ctx<'_>,
    act: Tensor,
    w: Tensor,
    heads: u32,
    n: u32,
    d: u32,
    w_transposed: bool,
    y: Tensor,
) -> Result<(), Error> {
    const OP: &str = "linear.mix_heads";
    let entry = dtype_dispatch!(OP, act.dtype, { Bf16 => "mix_heads_bfloat16" });
    dtype_dispatch!(OP, w.dtype, { Bf16 => () });
    dtype_dispatch!(OP, y.dtype, { Bf16 => () });
    nonzero(OP, "the head count", heads)?;
    nonzero(OP, "the mixed head count", n)?;
    nonzero(OP, "the head width", d)?;
    let rows = nonzero(OP, "rows", act.rows)?;
    let wide = |a: u32, b: u32| u64::from(a) * u64::from(b);
    if u64::from(act.width) != wide(heads, d)
        || wide(w.rows, w.width) != wide(n, heads)
        || u64::from(y.width) != wide(n, d)
        || y.rows != rows
    {
        return Err(refuse(
            OP,
            format!(
                "act {rows}x{}, weight {}x{} and y {}x{} are not {heads} heads x {d} mixed to {n}",
                act.width, w.rows, w.width, y.rows, y.width
            ),
        ));
    }
    ctx.fire(
        Fire::at("linear/mix_heads.metal", entry)
            .apply(Grid::of([d, n, rows], [d.min(64), n.min(4), 1])),
        &[
            act.arg(),
            w.arg(),
            y.arg_mut(),
            heads.arg(),
            n.arg(),
            d.arg(),
            u32::from(w_transposed).arg(),
        ],
    )
}

/// A product a head (`Linear::BatchedMatmul`): `y[t, h, n] = sum_k
/// act[t, h, k] * w[h, n, k]`, each head's `w` stored `[n, k]`, or `[k, n]`
/// when `!w_transposed`.
#[allow(clippy::too_many_arguments)]
pub fn batched_matmul(
    ctx: &Ctx<'_>,
    act: Tensor,
    w: Tensor,
    heads: u32,
    k: u32,
    n: u32,
    w_transposed: bool,
    y: Tensor,
) -> Result<(), Error> {
    const OP: &str = "linear.batched_matmul";
    let entry = dtype_dispatch!(OP, act.dtype, { Bf16 => "batched_matmul_bfloat16" });
    dtype_dispatch!(OP, w.dtype, { Bf16 => () });
    dtype_dispatch!(OP, y.dtype, { Bf16 => () });
    nonzero(OP, "the head count", heads)?;
    nonzero(OP, "the head width", k)?;
    nonzero(OP, "the product's head width", n)?;
    let rows = nonzero(OP, "rows", act.rows)?;
    let wide = |a: u32, b: u32| u64::from(a) * u64::from(b);
    if u64::from(act.width) != wide(heads, k)
        || u128::from(wide(w.rows, w.width)) != u128::from(wide(heads, n)) * u128::from(k)
        || u64::from(y.width) != wide(heads, n)
        || y.rows != rows
    {
        return Err(refuse(
            OP,
            format!(
                "act {rows}x{}, weight {}x{} and y {}x{} are not {heads} heads of {k} made {n}",
                act.width, w.rows, w.width, y.rows, y.width
            ),
        ));
    }
    ctx.fire(
        Fire::at("linear/mix_heads.metal", entry)
            .apply(Grid::of([n, heads, rows], [n.min(64), heads.min(4), 1])),
        &[
            act.arg(),
            w.arg(),
            y.arg_mut(),
            heads.arg(),
            k.arg(),
            n.arg(),
            u32::from(w_transposed).arg(),
        ],
    )
}
