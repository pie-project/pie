//! The norms from `kernels/elemwise/norm.slang`, one workgroup a normed
//! run: RMS (`elemwise.rmsnorm` and its weight and axis forms, unscaled),
//! gated RMS (`rmsnorm_gated`, `rmsnorm_gated_by`), layer norm with and
//! without its affine, the residual blend (`res_blend`) and the per-column
//! `standardize`. The normed rows are bound whole; a window's first row
//! ([`RowSpan`]) is the fire's data.

use dtype::Dtype;

use crate::kernels_slang::encode::{
    Arg, Ctx, Fire, Grid, dtype_dispatch, elementwise, elementwise_rows, nonzero, refuse, stated,
};
use crate::kernels_slang::error::Error;
use crate::kernels_slang::ssm::RowSpan;
use crate::kernels_slang::tensor::{Placed, Tensor};

const NORM: &str = "elemwise/norm.slang";

/// The workgroup width every rms instantiation is built at.
const GROUP: u32 = 256;

/// A weight read a column (`w_stride` 1).
const DENSE: u32 = 1;

/// The window's first row in `x`'s rows, bound whole: what the kernels read
/// from the fire block, as every windowed kernel does.
fn first(window: RowSpan) -> u32 {
    window.row0
}

/// Workgroups an RMS norm's x axis carries before its runs ride y
/// (`PIE_NORM_FOLD` in `elemwise/norm.slang`), under the 65535 a dimension
/// may launch.
const FOLD: u32 = 32_768;

/// The grid of an RMS norm's runs, one workgroup a run (`width / axis` of
/// each of `rows`), and the runs: along x where they fit one dimension
/// (65535, the most wgpu and many Vulkan drivers launch), else rows of
/// [`FOLD`] over y, the kernel reading its run as `x + y * FOLD` and the
/// runs past the last idle.
fn grid(op: &'static str, width: u32, axis: u32, rows: u32) -> Result<(Grid, u32), Error> {
    nonzero(op, "width", width)?;
    nonzero(op, "rows", rows)?;
    nonzero(op, "the normed axis", axis)?;
    if axis > width || !width.is_multiple_of(axis) {
        return Err(refuse(
            op,
            format!("the {width}-wide row is not a whole number of {axis}-wide normed axes"),
        ));
    }
    if !axis.is_multiple_of(2) {
        return Err(refuse(
            op,
            format!("a {axis}-wide run is odd; rows land two values a word"),
        ));
    }
    let groups = (width / axis)
        .checked_mul(rows)
        .ok_or_else(|| refuse(op, format!("{rows} rows of {width} will not launch")))?;
    let along = if groups <= 65_535 { groups } else { FOLD };
    let lanes = along
        .checked_mul(GROUP)
        .ok_or_else(|| refuse(op, format!("{groups} workgroups will not launch")))?;
    Ok((
        Grid::of([lanes, groups.div_ceil(along), 1], [GROUP, 1, 1]),
        groups,
    ))
}

/// Whether the learned planes a norm of bf16 rows reads are f32, or the rows'
/// own element; two unlike, or another element, no form reads.
fn wide_planes(op: &'static str, rows: Tensor, planes: &[Tensor]) -> Result<bool, Error> {
    if rows.dtype != Dtype::Bf16 {
        return Err(Error::DtypeUnsupported {
            op,
            dtype: rows.dtype,
        });
    }
    if planes.iter().all(|plane| plane.dtype == Dtype::Bf16) {
        return Ok(false);
    }
    if planes.iter().all(|plane| plane.dtype == Dtype::F32) {
        return Ok(true);
    }
    let of: Vec<_> = planes.iter().map(|plane| plane.dtype).collect();
    Err(refuse(
        op,
        format!("learned planes of {of:?} on bf16 rows: a norm reads them all bf16, or all f32"),
    ))
}

#[allow(clippy::too_many_arguments)]
fn rms(
    ctx: &Ctx<'_>,
    x: Tensor,
    weight: Tensor,
    y: Tensor,
    eps: f32,
    axis: u32,
    w_stride: u32,
    plus_one: bool,
    window: RowSpan,
) -> Result<(), Error> {
    const OP: &str = "elemwise.rmsnorm";
    let entry = match wide_planes(OP, x, &[weight])? {
        true => "elemwise_norm_rms_f32_planes_bf16",
        false => "elemwise_norm_rms_bf16",
    };
    let rows = window.held(OP, x)?;
    let (grid, runs) = grid(OP, x.width, axis, rows)?;
    ctx.fire(
        Fire::at(NORM, entry).apply(grid),
        &[
            x.arg(),
            weight.arg(),
            y.arg_mut(),
            eps.arg(),
            stated(OP, axis)?.arg(),
            w_stride.arg(),
            u32::from(plus_one).arg(),
            1.0f32.arg(),
            (x.width / axis).arg(),
            runs.arg(),
            first(window).arg(),
        ],
    )
}

/// `y = x / rms(x) * weight` over the whole row.
pub fn rmsnorm(
    ctx: &Ctx<'_>,
    x: Tensor,
    weight: Tensor,
    eps: f32,
    y: Tensor,
    window: RowSpan,
) -> Result<(), Error> {
    rms(ctx, x, weight, y, eps, x.width, DENSE, false, window)
}

/// `y = x / rms(x) * (1 + weight)` over the whole row.
pub fn rmsnorm_plus_one(
    ctx: &Ctx<'_>,
    x: Tensor,
    weight: Tensor,
    eps: f32,
    y: Tensor,
    window: RowSpan,
) -> Result<(), Error> {
    rms(ctx, x, weight, y, eps, x.width, DENSE, true, window)
}

/// Each `head_dim`-wide head normed alone, one `head_dim`-wide weight for all.
pub fn rmsnorm_per_head(
    ctx: &Ctx<'_>,
    x: Tensor,
    weight: Tensor,
    head_dim: u32,
    eps: f32,
    y: Tensor,
    window: RowSpan,
) -> Result<(), Error> {
    rms(ctx, x, weight, y, eps, head_dim, DENSE, false, window)
}

/// As [`rmsnorm_per_head`], times `1 + weight`.
pub fn rmsnorm_per_head_plus_one(
    ctx: &Ctx<'_>,
    x: Tensor,
    weight: Tensor,
    head_dim: u32,
    eps: f32,
    y: Tensor,
    window: RowSpan,
) -> Result<(), Error> {
    rms(ctx, x, weight, y, eps, head_dim, DENSE, true, window)
}

/// Each `group`-wide run normed alone, times `1 + weight` from a bank as wide
/// as the row.
pub fn rmsnorm_grouped_plus_one(
    ctx: &Ctx<'_>,
    x: Tensor,
    weight: Tensor,
    group: u32,
    eps: f32,
    y: Tensor,
    window: RowSpan,
) -> Result<(), Error> {
    const OP: &str = "elemwise.rmsnorm";
    let axis = nonzero(OP, "the group width", group)?;
    if !x.width.is_multiple_of(axis) {
        return Err(refuse(
            OP,
            format!(
                "the {}-wide row is not a whole number of {axis}-wide groups",
                x.width
            ),
        ));
    }
    let groups = x.width / axis;
    let bank = weight.width * weight.rows.max(1);
    if bank != x.width {
        return Err(refuse(
            OP,
            format!(
                "the weight bank is {bank} wide and the {groups} groups of {axis} span {}",
                x.width
            ),
        ));
    }
    let entry = match wide_planes(OP, x, &[weight])? {
        true => "elemwise_norm_rms_grouped_f32_planes_bf16",
        false => "elemwise_norm_rms_grouped_bf16",
    };
    let rows = window.held(OP, x)?;
    let (grid, runs) = grid(OP, x.width, axis, rows)?;
    ctx.fire(
        Fire::at(NORM, entry).apply(grid),
        &[
            x.arg(),
            weight.arg(),
            y.arg_mut(),
            eps.arg(),
            stated(OP, axis)?.arg(),
            DENSE.arg(),
            1u32.arg(),
            1.0f32.arg(),
            stated(OP, groups)?.arg(),
            runs.arg(),
            first(window).arg(),
        ],
    )
}

/// Each `head_dim`-wide head normed alone, unscaled.
pub fn rmsnorm_no_scale(
    ctx: &Ctx<'_>,
    x: Tensor,
    head_dim: u32,
    eps: f32,
    y: Tensor,
    window: RowSpan,
) -> Result<(), Error> {
    const OP: &str = "elemwise.rmsnorm";
    let entry = dtype_dispatch!(OP, x.dtype, { Bf16 => "elemwise_norm_rms_unscaled_bf16" });
    let rows = window.held(OP, x)?;
    let (grid, runs) = grid(OP, x.width, head_dim, rows)?;
    ctx.fire(
        Fire::at(NORM, entry).apply(grid),
        &[
            x.arg(),
            y.arg_mut(),
            eps.arg(),
            stated(OP, head_dim)?.arg(),
            (x.width / head_dim).arg(),
            runs.arg(),
            first(window).arg(),
        ],
    )
}

/// The gated norm's kernel, of f32 rows or bf16 ones, weighted or not, their
/// gate a sigmoid or a SiLU.
fn gated_entry(
    op: &'static str,
    x: Tensor,
    gate: Tensor,
    weighted: bool,
    sigmoid: bool,
) -> Result<&'static str, Error> {
    dtype_dispatch!(op, gate.dtype, { Bf16 => () });
    Ok(dtype_dispatch!(op, x.dtype, {
        F32 => match (weighted, sigmoid) {
            (true, true) => "elemwise_norm_gated_rms_sigmoid_bf16",
            (true, false) => "elemwise_norm_gated_rms_bf16",
            (false, true) => "elemwise_norm_gated_rms_unscaled_sigmoid_bf16",
            (false, false) => "elemwise_norm_gated_rms_unscaled_bf16",
        },
        Bf16 => match (weighted, sigmoid) {
            (true, true) => "elemwise_norm_gated_rms_sigmoid_rows_bf16",
            (true, false) => "elemwise_norm_gated_rms_rows_bf16",
            (false, true) => "elemwise_norm_gated_rms_unscaled_sigmoid_rows_bf16",
            (false, false) => "elemwise_norm_gated_rms_unscaled_rows_bf16",
        }
    }))
}

#[allow(clippy::too_many_arguments)]
fn gated(
    ctx: &Ctx<'_>,
    op: &'static str,
    entry: &'static str,
    x: Tensor,
    gate: Tensor,
    weight: Option<Tensor>,
    vd: u32,
    eps: f32,
    y: Tensor,
    span: crate::kernels_slang::ssm::RowSpan,
) -> Result<(), Error> {
    debug_assert!(
        weight.is_none_or(|w| w.dtype == Dtype::F32),
        "`{op}` scales by an f32 weight"
    );
    nonzero(op, "rows", x.rows)?;
    let rows = span.rows(op, &[x, gate, y])?;
    let (grid, runs) = grid(op, x.width, vd, rows)?;
    let first = first(span);
    ctx.fire(
        Fire::at(NORM, entry).apply(grid),
        &[
            &[x.arg(), gate.arg()][..],
            weight.map(|w| w.arg()).as_slice(),
            &[
                y.arg_mut(),
                eps.arg(),
                stated(op, vd)?.arg(),
                (x.width / vd).arg(),
                runs.arg(),
                first.arg(),
            ],
        ]
        .concat(),
    )
}

/// `y = x / rms(x) * weight * gate` (no weight, 1), each `head_dim`-wide head normed alone;
/// the gate is `z * sigmoid(z)`, or `sigmoid(z)` with `sigmoid_gate`.
#[allow(clippy::too_many_arguments)]
pub fn rmsnorm_gated(
    ctx: &Ctx<'_>,
    x: Tensor,
    gate: Tensor,
    weight: Option<Tensor>,
    head_dim: u32,
    eps: f32,
    sigmoid_gate: bool,
    y: Tensor,
    span: crate::kernels_slang::ssm::RowSpan,
) -> Result<(), Error> {
    const OP: &str = "elemwise.rmsnorm_gated";
    let entry = gated_entry(OP, x, gate, weight.is_some(), sigmoid_gate)?;
    let vd = nonzero(OP, "the stated value-head width", head_dim)?;
    gated(ctx, OP, entry, x, gate, weight, vd, eps, y, span)
}

/// The row normed in `heads` equal heads, each gated by `sigmoid(z)`.
#[allow(clippy::too_many_arguments)]
pub fn rmsnorm_gated_by(
    ctx: &Ctx<'_>,
    x: Tensor,
    gate: Tensor,
    weight: Option<Tensor>,
    heads: u32,
    eps: f32,
    y: Tensor,
    span: crate::kernels_slang::ssm::RowSpan,
) -> Result<(), Error> {
    const OP: &str = "elemwise.rmsnorm_gated_by";
    let entry = gated_entry(OP, x, gate, weight.is_some(), true)?;
    nonzero(OP, "the stated head count", heads)?;
    if x.width == 0 || !x.width.is_multiple_of(heads) {
        return Err(refuse(
            OP,
            format!(
                "the {}-wide normed row does not divide by the stated head count {heads}",
                x.width
            ),
        ));
    }
    gated(
        ctx,
        OP,
        entry,
        x,
        gate,
        weight,
        x.width / heads,
        eps,
        y,
        span,
    )
}

fn row_grid(op: &'static str, x: Tensor, window: RowSpan) -> Result<Grid, Error> {
    nonzero(op, "width", x.width)?;
    let rows = window.held(op, x)?;
    if x.dtype == Dtype::Bf16 && !x.width.is_multiple_of(2) {
        return Err(refuse(
            op,
            format!(
                "a {}-wide bf16 row is odd; rows land two values a word",
                x.width
            ),
        ));
    }
    let lanes = rows
        .checked_mul(GROUP)
        .ok_or_else(|| refuse(op, format!("{rows} rows will not launch")))?;
    Ok(Grid::of([lanes, 1, 1], [GROUP, 1, 1]))
}

/// `y = (x - mean) / sqrt(var + eps) * weight + bias` over each row.
pub fn layernorm(
    ctx: &Ctx<'_>,
    x: Tensor,
    weight: Tensor,
    bias: Tensor,
    eps: f32,
    y: Tensor,
    window: RowSpan,
) -> Result<(), Error> {
    const OP: &str = "elemwise.layernorm";
    let entry = match wide_planes(OP, x, &[weight, bias])? {
        true => "elemwise_norm_layernorm_f32_planes_bf16",
        false => "elemwise_norm_layernorm_bf16",
    };
    ctx.fire(
        Fire::at(NORM, entry).apply(row_grid(OP, x, window)?),
        &[
            x.arg(),
            weight.arg(),
            bias.arg(),
            y.arg_mut(),
            eps.arg(),
            stated(OP, x.width)?.arg(),
            first(window).arg(),
        ],
    )
}

/// Each row standardized, with no weight and no bias.
pub fn layernorm_no_scale(
    ctx: &Ctx<'_>,
    x: Tensor,
    eps: f32,
    y: Tensor,
    window: RowSpan,
) -> Result<(), Error> {
    const OP: &str = "elemwise.layernorm";
    let entry = dtype_dispatch!(OP, x.dtype, {
        Bf16 => "elemwise_norm_layernorm_unscaled_bf16",
        F32 => "elemwise_norm_layernorm_unscaled_f32",
    });
    ctx.fire(
        Fire::at(NORM, entry).apply(row_grid(OP, x, window)?),
        &[
            x.arg(),
            y.arg_mut(),
            eps.arg(),
            stated(OP, x.width)?.arg(),
            first(window).arg(),
        ],
    )
}

/// The most candidate blocks the shader's softmax scratch holds.
pub const MAX_BLEND_BLOCKS: usize = 32;

/// `y` blended from `prefix` and `blocks`, which the caller lays as stacked
/// planes (`blocks[0]` the first, each `y.rows x y.width` after it), the first
/// from element `first` of its binding.
pub fn res_blend(
    ctx: &Ctx<'_>,
    prefix: Placed,
    (blocks, first): (&[Tensor], u32),
    weight: Tensor,
    eps: f32,
    proj: Tensor,
    y: Placed,
) -> Result<(), Error> {
    const OP: &str = "elemwise.res_blend";
    let entry = dtype_dispatch!(OP, y.dtype, { Bf16 => "elemwise_norm_res_blend_bf16" });
    if wide_planes(OP, *y, &[weight, proj])? {
        return Err(refuse(OP, "its planes are f32 and its one form reads bf16"));
    }
    if blocks.len() > MAX_BLEND_BLOCKS {
        return Err(refuse(
            OP,
            format!(
                "{} candidate blocks exceed the shader's softmax scratch bound of \
                 {MAX_BLEND_BLOCKS}",
                blocks.len()
            ),
        ));
    }
    let rows = nonzero(OP, "rows", y.rows)?;
    let hidden = nonzero(OP, "the blended row's width", y.width)?;
    if !hidden.is_multiple_of(2) {
        return Err(refuse(
            OP,
            format!("a {hidden}-wide row is odd; rows land two values a word"),
        ));
    }
    let n_blocks = u32::try_from(blocks.len()).unwrap_or(u32::MAX);
    let lanes = rows
        .checked_mul(GROUP)
        .ok_or_else(|| refuse(OP, format!("the grid will not launch: {rows} rows")))?;
    // No blocks: the stack is never read; where two views of a buffer may
    // not overlap it binds none rather than the prefix again.
    let stack = match blocks.first() {
        Some(stack) => stack.arg(),
        None if !ctx.binds_overlap() => ctx.absent()?,
        None => prefix.arg(),
    };
    ctx.fire(
        Fire::at(NORM, entry).apply(Grid::of([lanes, 1, 1], [GROUP, 1, 1])),
        &[
            prefix.arg(),
            stack,
            weight.arg(),
            proj.arg(),
            y.arg_mut(),
            stated(OP, n_blocks)?.arg(),
            stated(OP, hidden)?.arg(),
            stated(OP, rows)?.arg(),
            eps.arg(),
            prefix.at.arg(),
            first.arg(),
            y.at.arg(),
        ],
    )
}

/// `out = (out - bias) * scale` by column, in place. Rows of odd width may
/// start mid-word.
pub fn standardize(
    ctx: &Ctx<'_>,
    bias: Tensor,
    scale: Tensor,
    out: impl Into<Placed>,
) -> Result<(), Error> {
    const OP: &str = "elemwise.standardize";
    let out: Placed = out.into();
    let odd = !out.width.is_multiple_of(2);
    let entry = match (odd, wide_planes(OP, *out, &[bias, scale])?) {
        (false, true) => "elemwise_norm_standardize_f32_planes_bf16",
        (false, false) => "elemwise_norm_standardize_bf16",
        (true, true) => "elemwise_norm_standardize_halves_f32_planes_bf16",
        (true, false) => "elemwise_norm_standardize_halves_bf16",
    };
    let [width, rows, _] = elementwise_rows(OP, out.width, out.rows)?;
    if !odd && !out.at.is_multiple_of(2) {
        return Err(refuse(
            OP,
            format!(
                "{} values before rows of {width}, which start at a word",
                out.at
            ),
        ));
    }
    for (what, plane) in [("bias", bias), ("scale", scale)] {
        if u64::from(plane.rows) * u64::from(plane.width) != u64::from(width) {
            return Err(refuse(
                OP,
                format!(
                    "the {what} plane is a {} x {} plane, and this row reads one \
                     scalar per column of a {width}-wide rectangle",
                    plane.rows, plane.width
                ),
            ));
        }
    }
    if odd {
        // (a word more where the rows start inside one, on every launch: a
        // recording serves rows that start either way)
        let [n, _, _] = elementwise(OP, width, rows)?;
        let grid = crate::kernels_slang::encode::flat_grid(n / 2 + 1);
        return ctx.fire(
            Fire::at(NORM, entry).apply(grid),
            &[
                out.arg_mut(),
                bias.arg(),
                scale.arg(),
                rows.arg(),
                width.arg(),
                out.at.arg(),
            ],
        );
    }
    ctx.fire(
        Fire::at(NORM, entry).apply(Grid::of([width.div_ceil(2), rows, 1], [GROUP, 1, 1])),
        &[
            out.arg_mut(),
            bias.arg(),
            scale.arg(),
            stated(OP, width)?.arg(),
            stated(OP, rows)?.arg(),
            out.at.arg(),
        ],
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels_slang::Target;
    use crate::kernels_slang::ssm::RowSpan;

    /// A gated norm launches a workgroup a head: past what one axis takes,
    /// its heads ride another.
    #[test]
    fn a_gated_norm_s_heads_past_one_axis_ride_another() {
        let names = crate::naming::Names::new(Target::Wgsl);
        names.max_groups.set(Some([65_535; 3]));
        for rows in [8_191, 8_192, 10_240] {
            let (heads, vd) = (8, 128);
            let plane = |dtype| Tensor::new(0, rows, heads * vd, dtype);
            let x = plane(Dtype::F32);
            let weight = Tensor::new(0, 1, vd, Dtype::F32);
            let (gate, y) = (plane(Dtype::Bf16), plane(Dtype::Bf16));
            let span = RowSpan::whole(x);
            rmsnorm_gated(&names, x, gate, Some(weight), vd, 1e-6, false, y, span)
                .unwrap_or_else(|why| panic!("{rows} rows: {why:?}"));
        }
    }
}
