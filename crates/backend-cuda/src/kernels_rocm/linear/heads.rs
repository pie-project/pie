//! Products over an attention's heads (`linear.batched_matmul` within each,
//! `linear.mix_heads` across them) from `linear/heads.hip`.

use dtype::Dtype;

use crate::kernels_cuda::error::Error;
use crate::kernels_cuda::jit::{Arg, Ctx, Fire, Launch, kernel, refuse, stated};
use crate::kernels_cuda::tensor::Tensor;

const BLOCK: u32 = 256;

/// `y[t, h, o] = sum_i act[t, h, i] * w[h, o, i]` over `heads` heads of `k`,
/// `w` `[heads, n, k]`, or `[heads, k, n]` where not `w_transposed`.
#[allow(clippy::too_many_arguments)]
pub fn batched_matmul(
    ctx: &Ctx,
    act: Tensor,
    w: Tensor,
    heads: u32,
    k: u32,
    n: u32,
    w_transposed: bool,
    y: &mut Tensor,
) -> Result<(), Error> {
    let wide = |of: u32| u64::from(heads) * u64::from(of);
    fire(
        ctx,
        ("linear.batched_matmul", "batched_matmul"),
        [act, w, *y],
        [wide(k), wide(n) * u64::from(k), wide(n)],
        [heads, k, n],
        [n.div_ceil(BLOCK), heads],
        w_transposed,
    )
}

/// `y[t, o] = sum_h act[t, h] * w[o, h]` over `heads` heads of `d`, `w` `[n,
/// heads]`, or `[heads, n]` where not `w_transposed`.
#[allow(clippy::too_many_arguments)]
pub fn mix_heads(
    ctx: &Ctx,
    act: Tensor,
    w: Tensor,
    heads: u32,
    n: u32,
    d: u32,
    w_transposed: bool,
    y: &mut Tensor,
) -> Result<(), Error> {
    let by = |a: u32, b: u32| u64::from(a) * u64::from(b);
    fire(
        ctx,
        ("linear.mix_heads", "mix_heads"),
        [act, w, *y],
        [by(heads, d), by(n, heads), by(n, d)],
        [heads, d, n],
        [d.div_ceil(BLOCK), n],
        w_transposed,
    )
}

/// `entry` over `[act, w, y]`, whose row, whole and row hold `held`
/// elements; `shape` is the kernel's `heads`, `inner` and `n`.
fn fire(
    ctx: &Ctx,
    (op, entry): (&'static str, &'static str),
    [act, w, y]: [Tensor; 3],
    held: [u64; 3],
    [heads, inner, n]: [u32; 3],
    [across, down]: [u32; 2],
    w_transposed: bool,
) -> Result<(), Error> {
    for t in [act, w, y] {
        if t.dtype != Dtype::Bf16 {
            return Err(refuse(op, format!("a {:?} plane: it takes bf16", t.dtype)));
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
    ctx.fire(
        op,
        Fire::at(kernel(
            "linear/heads.hip",
            &format!("::pie::linear::{entry}<::pie::bf16, {w_transposed}>"),
        ))
        .apply(Launch::grid([across, down, y.rows], [BLOCK, 1, 1])),
        &[
            act.arg(),
            w.arg(),
            y.arg(),
            stated(op, y.rows)?.arg(),
            stated(op, heads)?.arg(),
            stated(op, inner)?.arg(),
            stated(op, n)?.arg(),
            ctx.stage(),
        ],
    )
}
