//! Host-only: fallback launcher and tests for `kernels/cuda/elemwise/rope.cu`
//! (owned on CUDA by `kernels/cuda/elemwise/elemwise.poem`).

#![allow(clippy::too_many_arguments)]

use super::*;
use crate::kernels_cuda::error::Error;
use crate::kernels_cuda::jit::{
    Arg, ArgValue, Ctx, Fire, Launch, aligned16, dtype_dispatch, kernel, nonzero, refuse, stated,
};
use crate::kernels_cuda::tensor::Tensor;
use dtype::Dtype;

const ROPE: &str = "elemwise/rope.cu";

pub const ROTATE_BLOCK: u32 = 256;

pub fn partial_q(
    ctx: &Ctx,
    q: &mut Tensor,
    positions: Tensor,
    rotary_dim: u32,
    head_dim: u32,
    theta: f32,
    span: u32,
) -> Result<(), Error> {
    const OP: &str = "elemwise.rope";
    positions_stream(OP, positions, q);
    let k = Tensor::new(q.ptr, q.rows, 0, q.dtype);
    rope_partial(ctx, OP, *q, k, positions, rotary_dim, head_dim, theta, span)
}

pub use poem_ir::Yarn;

#[allow(clippy::too_many_arguments)]
pub fn partial_last(
    ctx: &Ctx,
    q: &mut Tensor,
    positions: Tensor,
    rotary_dim: u32,
    head_dim: u32,
    theta: f32,
    interleaved: bool,
    inverse: bool,
    yarn: Option<Yarn>,
) -> Result<(), Error> {
    const OP: &str = "elemwise.rope";
    let (factor, low_dim, high_dim) = match yarn {
        Some(y) => {
            nonzero(
                OP,
                "the position span this layer's YaRN ramp states",
                y.original_max_position,
            )?;
            let (low, high) = y.ramp(rotary_dim, theta);
            (y.factor, low, high)
        }
        None => (UNSCALED, 0.0, 0.0),
    };
    let t = dtype_dispatch!(OP, q.dtype, { Bf16 => "::pie::bf16", F32 => "float" });
    positions_stream(OP, positions, q);
    if rotary_dim > head_dim {
        return Err(refuse(
            OP,
            format!(
                "the rotated tail is {rotary_dim} wide, wider than the {head_dim}-wide head \
                 it sits at the end of"
            ),
        ));
    }
    let num_q_heads = q_heads(OP, q.width, head_dim)?;
    // A row's heads over blocks of eight (DeepSeek-V4: 64 heads, a 64-wide
    // tail), the angles worked out once a block rather than once a head and
    // pair: the same values land.
    let half = rotary_dim / 2;
    // Four pairs a thread over 16- or 8-byte runs, a block as many heads as
    // fill it, the angles the spread form's.
    if q.dtype == Dtype::Bf16
        && ctx.tuning().rows_vec()
        && half > 0
        && half <= ROTATE_BLOCK
        && rotary_dim.is_multiple_of(8)
        && head_dim.is_multiple_of(8)
        && aligned16(q.ptr)
    {
        let heads_per_block = (ROTATE_BLOCK / (half / 4)).max(1);
        return ctx.fire(
            OP,
            Fire::at(kernel(ROPE, "::pie::elemwise::rope_partial_last_vec")).apply(
                Launch::grid(
                    [q.rows, num_q_heads.div_ceil(heads_per_block), 1],
                    [ROTATE_BLOCK, 1, 1],
                )
                .smem(half * 8)
                .programmatic(ctx.tuning().pdl()),
            ),
            &[
                q.arg(),
                positions.arg(),
                stated(OP, num_q_heads)?.arg(),
                stated(OP, head_dim)?.arg(),
                stated(OP, rotary_dim)?.arg(),
                theta.arg(),
                inverse.arg(),
                interleaved.arg(),
                factor.arg(),
                low_dim.arg(),
                high_dim.arg(),
                stated(OP, heads_per_block)?.arg(),
                ctx.stage(),
            ],
        );
    }
    if q.dtype == Dtype::Bf16 && half > 0 && half <= ROTATE_BLOCK {
        const HEADS: u32 = 8;
        let heads = num_q_heads;
        return ctx.fire(
            OP,
            Fire::at(kernel(ROPE, "::pie::elemwise::rope_partial_last_spread")).apply(
                Launch::grid([q.rows, heads.div_ceil(HEADS), 1], [ROTATE_BLOCK, 1, 1])
                    .smem(half * 8),
            ),
            &[
                q.arg(),
                positions.arg(),
                stated(OP, num_q_heads)?.arg(),
                stated(OP, head_dim)?.arg(),
                stated(OP, rotary_dim)?.arg(),
                theta.arg(),
                inverse.arg(),
                interleaved.arg(),
                factor.arg(),
                low_dim.arg(),
                high_dim.arg(),
                stated(OP, HEADS)?.arg(),
                ctx.stage(),
            ],
        );
    }
    ctx.fire(
        OP,
        Fire::at(kernel(
            ROPE,
            &format!("::pie::elemwise::rope_partial_last<{t}>"),
        ))
        .apply(Launch::per_row(q.rows, ROTATE_BLOCK)),
        &[
            q.arg(),
            q.arg(),
            positions.arg(),
            stated(OP, num_q_heads)?.arg(),
            0_i32.arg(),
            stated(OP, head_dim)?.arg(),
            stated(OP, rotary_dim)?.arg(),
            theta.arg(),
            inverse.arg(),
            interleaved.arg(),
            factor.arg(),
            low_dim.arg(),
            high_dim.arg(),
            ctx.stage(),
        ],
    )
}

#[allow(clippy::too_many_arguments)]
fn rope_partial(
    ctx: &Ctx,
    op: &'static str,
    q: Tensor,
    k: Tensor,
    positions: Tensor,
    rotary_dim: u32,
    head_dim: u32,
    theta: f32,
    span: u32,
) -> Result<(), Error> {
    let t = dtype_dispatch!(op, q.dtype, { Bf16 => "::pie::bf16", F32 => "float" });
    let num_q_heads = q_heads(op, q.width, head_dim)?;
    let num_kv_heads = heads(op, k.width, head_dim)?;
    ctx.fire(
        op,
        Fire::at(kernel(ROPE, &format!("::pie::elemwise::rope_partial<{t}>")))
            .apply(Launch::per_row(q.rows, ROTATE_BLOCK)),
        &[
            q.arg(),
            k.arg(),
            positions.arg(),
            0_i32.arg(),
            stated(op, num_q_heads)?.arg(),
            stated(op, num_kv_heads)?.arg(),
            stated(op, head_dim)?.arg(),
            stated(op, rotary_dim)?.arg(),
            stated(op, span)?.arg(),
            theta.arg(),
            ctx.stage(),
        ],
    )
}

/// The most pairs a table turns (`kRopeTablePairs`).
pub const TABLE_PAIRS: usize = 256;

#[repr(C)]
struct RopeTable {
    inv_freq: [f32; TABLE_PAIRS],
    mscale: f32,
}

/// The frequencies a rotation turns at.
#[derive(Debug, Clone, Copy)]
pub struct Freqs<'a> {
    pub inv_freq: &'a [f32],
    pub mscale: f32,
}

/// How a head's pairs sit: `(i, i + span)`, or `(2i, 2i + 1)` where
/// `interleaved`; `sections`, an interleaved M-RoPE's (t, h, w) split, where
/// the positions are triples.
#[derive(Debug, Clone, Copy)]
pub struct Pairs {
    pub head_dim: u32,
    pub span: u32,
    pub interleaved: bool,
    pub sections: Option<[u32; 3]>,
}

/// Turns q's and k's heads (`k` may be zero wide: q alone) at `freqs`, one
/// pair a stated frequency.
pub fn rope(
    ctx: &Ctx,
    op: &'static str,
    q: &mut Tensor,
    k: &mut Tensor,
    positions: Tensor,
    pairs: Pairs,
    freqs: Freqs<'_>,
) -> Result<(), Error> {
    let t = dtype_dispatch!(op, q.dtype, { Bf16 => "::pie::bf16", F32 => "float" });
    let Pairs {
        head_dim,
        span,
        interleaved,
        sections,
    } = pairs;
    nonzero(op, "the head width this rotation states", head_dim)?;
    let n = freqs.inv_freq.len();
    if n == 0 || n > TABLE_PAIRS {
        return Err(refuse(
            op,
            format!("a stated table turns 1 to {TABLE_PAIRS} pairs, not {n}"),
        ));
    }
    let turned = u32::try_from(n).unwrap_or(u32::MAX);
    let reach = if interleaved {
        2 * turned
    } else {
        span + turned
    };
    if (!interleaved && span < turned) || reach > head_dim {
        return Err(refuse(
            op,
            format!(
                "{turned} pairs {span} apart do not sit in a {head_dim}-wide head{}",
                if interleaved { " (interleaved)" } else { "" }
            ),
        ));
    }
    let heads = |what: &str, width: u32| -> Result<u32, Error> {
        if width.is_multiple_of(head_dim) {
            Ok(width / head_dim)
        } else {
            Err(refuse(
                op,
                format!(
                    "the {width}-wide {what} row is not a whole number of {head_dim}-wide heads"
                ),
            ))
        }
    };
    let num_q_heads = heads("query", q.width)?;
    let num_kv_heads = heads("key", k.width)?;
    let axes = if sections.is_some() { 3 } else { 1 };
    if positions.dtype != Dtype::I32 || positions.width != axes || positions.rows != q.rows {
        return Err(refuse(
            op,
            format!(
                "the position stream is {} x {} {:?}, and this rotation reads {axes} i32 a row \
                 of {} rows",
                positions.rows, positions.width, positions.dtype, q.rows
            ),
        ));
    }
    let [_, s1, s2] = sections.unwrap_or([0; 3]);
    let mut table = RopeTable {
        inv_freq: [0.0; TABLE_PAIRS],
        mscale: freqs.mscale,
    };
    table.inv_freq[..n].copy_from_slice(freqs.inv_freq);
    let rows = nonzero(op, "rows", q.rows)?;
    ctx.fire(
        op,
        Fire::at(kernel(ROPE, &format!("::pie::elemwise::rope_table<{t}>")))
            .apply(Launch::per_row(rows, ROTATE_BLOCK).smem(2 * turned * 4)),
        &[
            q.arg(),
            k.arg(),
            positions.arg(),
            stated(op, num_q_heads)?.arg(),
            stated(op, num_kv_heads)?.arg(),
            stated(op, head_dim)?.arg(),
            stated(op, turned)?.arg(),
            stated(op, span)?.arg(),
            interleaved.arg(),
            stated(op, s1)?.arg(),
            stated(op, s2)?.arg(),
            ArgValue::of(&table),
            ctx.stage(),
        ],
    )
}
