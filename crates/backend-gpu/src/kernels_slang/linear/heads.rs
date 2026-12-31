//! Products over an attention's heads (`linear.batched_matmul` within each,
//! `linear.mix_heads` across them) from `kernels/linear/heads.slang`.

use dtype::Dtype;

use crate::kernels_slang::encode::{Arg, Ctx, Fire, refuse};
use crate::kernels_slang::error::Error;
use crate::kernels_slang::tensor::{Placed, Tensor};

const HEADS: &str = "linear/heads.slang";

/// The workgroup width every instantiation is built at.
const GROUP: u32 = 256;

/// `y[t, h, o] = sum_i act[t, h, i] * w[h, o, i]` over `heads` heads of `k`,
/// `w` `[heads, n, k]`, or `[heads, k, n]` where not `w_transposed`.
#[allow(clippy::too_many_arguments)]
pub fn batched_matmul(
    ctx: &Ctx<'_>,
    act: impl Into<Placed>,
    w: Tensor,
    heads: u32,
    k: u32,
    n: u32,
    w_transposed: bool,
    y: impl Into<Placed>,
) -> Result<(), Error> {
    let wide = |of: u32| u64::from(heads) * u64::from(of);
    fire(
        ctx,
        ("linear.batched_matmul", "linear_heads_within"),
        [act.into(), w.into(), y.into()],
        [wide(k), wide(n) * u64::from(k), wide(n)],
        [heads, k, n],
        w_transposed,
    )
}

/// `y[t, o] = sum_h act[t, h] * w[o, h]` over `heads` heads of `d`, `w` `[n,
/// heads]`, or `[heads, n]` where not `w_transposed`.
#[allow(clippy::too_many_arguments)]
pub fn mix_heads(
    ctx: &Ctx<'_>,
    act: impl Into<Placed>,
    w: Tensor,
    heads: u32,
    n: u32,
    d: u32,
    w_transposed: bool,
    y: impl Into<Placed>,
) -> Result<(), Error> {
    let by = |a: u32, b: u32| u64::from(a) * u64::from(b);
    fire(
        ctx,
        ("linear.mix_heads", "linear_heads_mix"),
        [act.into(), w.into(), y.into()],
        [by(heads, d), by(n, heads), by(n, d)],
        [heads, d, n],
        w_transposed,
    )
}

/// `entry` over `[act, w, y]`, whose row, whole and row hold `held`
/// elements; `shape` is the shader's `heads`, `inner` and `n`.
fn fire(
    ctx: &Ctx<'_>,
    (op, entry): (&'static str, &'static str),
    [act, w, y]: [Placed; 3],
    held: [u64; 3],
    [heads, inner, n]: [u32; 3],
    w_transposed: bool,
) -> Result<(), Error> {
    for t in [act, w, y] {
        if t.dtype != Dtype::Bf16 {
            return Err(Error::DtypeUnsupported { op, dtype: t.dtype });
        }
    }
    let weight = u64::from(w.rows) * u64::from(w.width);
    if held.contains(&0)
        || [u64::from(act.width), weight, u64::from(y.width)] != held
        || act.rows != y.rows
    {
        return Err(refuse(
            op,
            format!(
                "{} rows of {}, a weight of {weight} and {} rows of {}: {heads} heads by {inner} \
                 and {n} hold {held:?}",
                act.rows, act.width, y.rows, y.width
            ),
        ));
    }
    if y.rows == 0 {
        return Ok(());
    }
    // The shader counts elements in 32 bits.
    let most = u64::from(y.rows) * held[0].max(held[2]);
    if most.max(weight) > u64::from(u32::MAX) {
        return Err(refuse(
            op,
            format!("{most} elements is more than one launch addresses"),
        ));
    }
    // (the first element may be its word's second)
    let lanes = (y.rows * y.width + y.at % 2).div_ceil(2);
    ctx.fire(
        Fire::at(HEADS, entry).threads([lanes, 1, 1], [GROUP, 1, 1]),
        &[
            act.arg(),
            w.arg(),
            y.arg_mut(),
            y.rows.arg(),
            heads.arg(),
            inner.arg(),
            n.arg(),
            u32::from(w_transposed).arg(),
            act.at.arg(),
            y.at.arg(),
        ],
    )
}
