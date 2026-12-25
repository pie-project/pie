use crate::kernels_metal::error::Error;
use dtype::Dtype;

use crate::kernels_metal::encode::{
    Arg, Ctx, Fire, Grid, dtype_dispatch, head_group, nonzero, refuse, stated,
};
use crate::kernels_metal::tensor::Tensor;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Yarn {
    pub factor: f32,
    pub beta_fast: f32,
    pub beta_slow: f32,
    pub original_max_position: u32,
}

const FILE: &str = "elemwise/rope_neox.metal";

fn rope_grid(
    op: &'static str,
    rotary: u32,
    width: u32,
    head_dim: u32,
    rows: u32,
) -> Result<[u32; 3], Error> {
    nonzero(op, "the rotated width", rotary)?;
    nonzero(op, "the head width this rotation states", head_dim)?;
    nonzero(op, "rows", rows)?;
    if !rotary.is_multiple_of(2) {
        return Err(refuse(
            op,
            format!("the rotated width {rotary} is not a whole number of pairs"),
        ));
    }
    if width == 0 || !width.is_multiple_of(head_dim) {
        return Err(refuse(
            op,
            format!("the {width}-wide row is not a whole number of {head_dim}-wide heads"),
        ));
    }
    Ok([rotary / 2, width / head_dim, rows])
}

fn positions_stream(op: &'static str, positions: Tensor, x: Tensor) {
    debug_assert_eq!(
        positions.dtype,
        Dtype::I32,
        "`{op}` reads an i32 position stream"
    );
    debug_assert_eq!(
        positions.rows, x.rows,
        "the position stream is one entry per rotated row"
    );
}

/// The first `rotary/2` pairs of each head turn, pair `i` being
/// `(i, i + span)` at `theta^(-i/span)`.
#[allow(clippy::too_many_arguments)]
fn rotate(
    ctx: &Ctx<'_>,
    op: &'static str,
    x: Tensor,
    positions: Tensor,
    base: f32,
    head_dim: u32,
    rotary: u32,
    span: u32,
) -> Result<(), Error> {
    let entry = dtype_dispatch!(op, x.dtype, {
        Bf16 => "neox_mb_bfloat16",
        F16 => "neox_mb_float16",
    });
    positions_stream(op, positions, x);
    let lanes = rope_grid(op, rotary, x.width, head_dim, x.rows)?;
    ctx.fire(
        Fire::at(FILE, entry).apply(Grid::of(lanes, head_group(lanes))),
        &[
            x.arg_mut(),
            positions.arg(),
            base.arg(),
            stated(op, head_dim)?.arg(),
            stated(op, span)?.arg(),
        ],
    )
}

#[allow(clippy::too_many_arguments)]
fn rotate_tail(
    ctx: &Ctx<'_>,
    op: &'static str,
    x: Tensor,
    positions: Tensor,
    theta: f32,
    head_dim: u32,
    rotary: u32,
    interleaved: bool,
    inverse: bool,
    yarn: Option<Yarn>,
) -> Result<(), Error> {
    let entry = dtype_dispatch!(op, x.dtype, { Bf16 => "neox_last_mb_bfloat16" });
    positions_stream(op, positions, x);
    let lanes = rope_grid(op, rotary, x.width, head_dim, x.rows)?;
    let (factor, low, high) = match yarn {
        Some(y) => {
            let max_position = nonzero(
                op,
                "the position span this layer's YaRN ramp states",
                y.original_max_position,
            )?;
            let rotated = stated(op, rotary)?;
            let (low, high) = ramp_bounds(
                rotated,
                theta,
                y.beta_fast,
                y.beta_slow,
                stated(op, max_position)?,
            );
            (y.factor, low, high)
        }
        None => (1.0, 0.0, 0.0),
    };
    ctx.fire(
        Fire::at(FILE, entry).apply(Grid::of(lanes, head_group(lanes))),
        &[
            x.arg_mut(),
            positions.arg(),
            theta.log2().arg(),
            stated(op, head_dim)?.arg(),
            i32::from(interleaved).arg(),
            (if inverse { -1.0f32 } else { 1.0f32 }).arg(),
            factor.arg(),
            low.arg(),
            high.arg(),
        ],
    )
}

#[derive(Clone, Copy)]
struct Ramp {
    factor: f32,

    low_dim: f32,

    high_dim: f32,

    mscale: f32,
}

#[allow(clippy::cast_precision_loss)]
fn ramp_bounds(
    head_dim: i32,
    theta: f32,
    beta_fast: f32,
    beta_slow: f32,
    original_max_position: i32,
) -> (f32, f32) {
    const TWO_PI: f32 = core::f32::consts::TAU;
    let ln_theta = theta.ln();
    let corr_dim = |rot: f32| -> f32 {
        head_dim as f32 * (original_max_position as f32 / (rot * TWO_PI)).ln() / (2.0 * ln_theta)
    };
    let low_dim = corr_dim(beta_fast).floor().max(0.0);
    let high_dim = corr_dim(beta_slow)
        .ceil()
        .min((head_dim / 2) as f32 - 1.0)
        .max(low_dim);
    (low_dim, high_dim)
}

#[allow(clippy::too_many_arguments)]
fn rotate_ramped(
    ctx: &Ctx<'_>,
    op: &'static str,
    x: Tensor,
    positions: Tensor,
    base: f32,
    head_dim: u32,
    ramp: Ramp,
    interleaved: bool,
) -> Result<(), Error> {
    let entry = dtype_dispatch!(op, x.dtype, {
        Bf16 => "neox_yarn_mb_bfloat16",
        F16 => "neox_yarn_mb_float16",
    });
    positions_stream(op, positions, x);
    let lanes = rope_grid(op, head_dim, x.width, head_dim, x.rows)?;
    ctx.fire(
        Fire::at(FILE, entry).apply(Grid::of(lanes, head_group(lanes))),
        &[
            x.arg_mut(),
            positions.arg(),
            base.arg(),
            stated(op, head_dim)?.arg(),
            ramp.factor.arg(),
            ramp.low_dim.arg(),
            ramp.high_dim.arg(),
            ramp.mscale.arg(),
            i32::from(interleaved).arg(),
        ],
    )
}

pub fn full(
    ctx: &Ctx<'_>,
    q: Tensor,
    k: Tensor,
    positions: Tensor,
    head_dim: u32,
    theta: f32,
    interleaved: bool,
) -> Result<(), Error> {
    const OP: &str = "elemwise.rope";
    debug_assert_eq!(k.dtype, q.dtype, "`{OP}` rotates q and k in one element");
    let base = theta.log2();
    if interleaved {
        // The ramped arm turns adjacent pairs; a factor of one leaves every
        // frequency where the plain rotation puts it.
        let ramp = Ramp {
            factor: 1.0,
            low_dim: 0.0,
            high_dim: 0.0,
            mscale: 1.0,
        };
        rotate_ramped(ctx, OP, q, positions, base, head_dim, ramp, true)?;
        return rotate_ramped(ctx, OP, k, positions, base, head_dim, ramp, true);
    }
    let span = head_dim / 2;
    rotate(ctx, OP, q, positions, base, head_dim, head_dim, span)?;
    rotate(ctx, OP, k, positions, base, head_dim, head_dim, span)
}

#[allow(clippy::too_many_arguments)]
pub fn partial(
    ctx: &Ctx<'_>,
    q: Tensor,
    k: Tensor,
    positions: Tensor,
    rotary_dim: u32,
    head_dim: u32,
    theta: f32,
    span: u32,
) -> Result<(), Error> {
    const OP: &str = "elemwise.rope";
    debug_assert_eq!(k.dtype, q.dtype, "`{OP}` rotates q and k in one element");
    let base = theta.log2();
    rotate(ctx, OP, q, positions, base, head_dim, rotary_dim, span)?;
    rotate(ctx, OP, k, positions, base, head_dim, rotary_dim, span)
}

pub fn partial_q(
    ctx: &Ctx<'_>,
    q: Tensor,
    positions: Tensor,
    rotary_dim: u32,
    head_dim: u32,
    theta: f32,
    span: u32,
) -> Result<(), Error> {
    const OP: &str = "elemwise.rope";
    rotate(
        ctx,
        OP,
        q,
        positions,
        theta.log2(),
        head_dim,
        rotary_dim,
        span,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn partial_last(
    ctx: &Ctx<'_>,
    q: Tensor,
    positions: Tensor,
    rotary_dim: u32,
    head_dim: u32,
    theta: f32,
    interleaved: bool,
    inverse: bool,
    yarn: Option<Yarn>,
) -> Result<(), Error> {
    const OP: &str = "elemwise.rope";
    if rotary_dim > head_dim {
        return Err(refuse(
            OP,
            format!(
                "the rotated tail is {rotary_dim} wide, wider than the {head_dim}-wide head \
                 it sits at the end of"
            ),
        ));
    }
    rotate_tail(
        ctx,
        OP,
        q,
        positions,
        theta,
        head_dim,
        rotary_dim,
        interleaved,
        inverse,
        yarn,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn yarn(
    ctx: &Ctx<'_>,
    q: Tensor,
    k: Tensor,
    positions: Tensor,
    head_dim: u32,
    theta: f32,
    factor: f32,
    beta_fast: f32,
    beta_slow: f32,
    attention_factor: f32,
    original_max_position: u32,
    interleaved: bool,
) -> Result<(), Error> {
    const OP: &str = "elemwise.rope";
    debug_assert_eq!(k.dtype, q.dtype, "`{OP}` rotates q and k in one element");
    let max_position = stated(
        OP,
        nonzero(
            OP,
            "the position span this checkpoint's YaRN block states",
            original_max_position,
        )?,
    )?;
    let width = stated(
        OP,
        nonzero(OP, "the head width this rotation states", head_dim)?,
    )?;
    let (low_dim, high_dim) = ramp_bounds(width, theta, beta_fast, beta_slow, max_position);
    let ramp = Ramp {
        factor,
        low_dim,
        high_dim,
        mscale: attention_factor,
    };
    let base = theta.log2();
    rotate_ramped(ctx, OP, q, positions, base, head_dim, ramp, interleaved)?;
    rotate_ramped(ctx, OP, k, positions, base, head_dim, ramp, interleaved)
}

/// The tables a rotation at stated frequencies reads, one copy for each
/// distinct table: a model states one (or one a layer kind), so this stays as
/// small as the models served.
fn interned(table: &[f32]) -> &'static [f32] {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    static TABLES: OnceLock<Mutex<HashMap<Vec<u32>, &'static [f32]>>> = OnceLock::new();
    let key: Vec<u32> = table.iter().map(|f| f.to_bits()).collect();
    let mut tables = TABLES
        .get_or_init(Default::default)
        .lock()
        .expect("rope table lock poisoned");
    tables
        .entry(key)
        .or_insert_with(|| Box::leak(table.to_vec().into_boxed_slice()))
}

/// Turns the first `pairs` pairs of each head at the frequencies a
/// checkpoint states: pair `i` at `inv_freq[i]`, cos and sin scaled by
/// `mscale`; pair `i` is `(i, i + span)`, or `(2i, 2i + 1)` interleaved.
#[allow(clippy::too_many_arguments)]
pub fn table(
    ctx: &Ctx<'_>,
    x: Tensor,
    positions: Tensor,
    head_dim: u32,
    pairs: u32,
    span: u32,
    interleaved: bool,
    inv_freq: &[f32],
    mscale: f32,
) -> Result<(), Error> {
    const OP: &str = "elemwise.rope";
    if inv_freq.len() < pairs as usize {
        return Err(refuse(
            OP,
            format!(
                "the stated table turns {} pairs, fewer than the {pairs} this rotation turns",
                inv_freq.len()
            ),
        ));
    }
    let reach = if interleaved { 2 * pairs } else { span + pairs };
    if reach > head_dim || (!interleaved && span < pairs) {
        return Err(refuse(
            OP,
            format!("{pairs} pairs {span} apart do not fit a {head_dim}-wide head"),
        ));
    }
    let table = interned(&inv_freq[..pairs as usize]);
    if std::mem::size_of_val(table) > 4096 {
        return Err(refuse(
            OP,
            format!("a {pairs}-pair table is past 4 KiB of constants"),
        ));
    }
    let entry = dtype_dispatch!(OP, x.dtype, { Bf16 => "neox_table_mb_bfloat16" });
    positions_stream(OP, positions, x);
    let lanes = rope_grid(OP, 2 * pairs, x.width, head_dim, x.rows)?;
    ctx.fire(
        Fire::at(FILE, entry).apply(Grid::of(lanes, head_group(lanes))),
        &[
            x.arg_mut(),
            positions.arg(),
            crate::kernels_metal::encode::ArgValue::F32s(table),
            stated(OP, head_dim)?.arg(),
            stated(OP, span)?.arg(),
            i32::from(interleaved).arg(),
            mscale.arg(),
        ],
    )
}
