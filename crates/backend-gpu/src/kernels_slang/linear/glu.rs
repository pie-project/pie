//! Gated linear units (`linear.glu` and its clamped, GPT-OSS and SiTU
//! forms, `linear.glu` packed and split, `linear.gelu_tanh`) from
//! `kernels/linear/glu.slang`, a pair of columns a lane.

use crate::kernels_slang::encode::{
    Arg, Ctx, Fire, Grid, dtype_dispatch, elementwise, elementwise_rows, flat_grid, refuse,
};
use crate::kernels_slang::error::Error;
use crate::kernels_slang::tensor::{Placed, Tensor};

/// The workgroup width every instantiation is built at.
const GROUP: u32 = 256;

const GLU: &str = "linear/glu.slang";

struct Halves {
    packed: Tensor,
    y: Tensor,
    grid: Grid,
    intermediate: u32,
}

fn halves(op: &'static str, packed: Tensor, intermediate: u32, y: Tensor) -> Result<Halves, Error> {
    if packed.width != intermediate.saturating_mul(2) || y.width != intermediate {
        return Err(refuse(
            op,
            format!(
                "the packed row is {} wide and lands {} where the intermediate is {intermediate}",
                packed.width, y.width
            ),
        ));
    }
    debug_assert_eq!(
        y.rows, packed.rows,
        "the activation lands one row per packed row"
    );
    if !intermediate.is_multiple_of(2) {
        return Err(refuse(
            op,
            format!("the intermediate {intermediate} is odd: a bf16 word holds a pair"),
        ));
    }
    let lanes = elementwise_rows(op, y.width / 2, y.rows)?;
    Ok(Halves {
        packed,
        y,
        grid: Grid::of(lanes, [GROUP, 1, 1]),
        intermediate,
    })
}

fn split_grid(op: &'static str, gate: Tensor, up: Tensor, y: Tensor) -> Result<(Grid, u32), Error> {
    if (up.rows, up.width) != (gate.rows, gate.width)
        || (y.rows, y.width) != (gate.rows, gate.width)
    {
        return Err(refuse(
            op,
            "the gate, up and output planes are not one rectangle",
        ));
    }
    let lanes = elementwise(op, gate.width, gate.rows)?;
    Ok((flat_grid(lanes[0] / 2 + 1), lanes[0]))
}

pub fn swiglu(ctx: &Ctx<'_>, packed: Placed, intermediate: u32, y: Placed) -> Result<(), Error> {
    const OP: &str = "linear.glu";
    let entry = dtype_dispatch!(OP, packed.dtype, { Bf16 => "linear_glu_swiglu_bf16" });
    let cut = halves(OP, *packed, intermediate, *y)?;
    ctx.fire(
        Fire::at(GLU, entry).apply(cut.grid),
        &[
            cut.packed.arg(),
            cut.y.arg_mut(),
            cut.intermediate.arg(),
            packed.at.arg(),
            y.at.arg(),
        ],
    )
}

pub fn swiglu_clamp(
    ctx: &Ctx<'_>,
    packed: Placed,
    intermediate: u32,
    limit: f32,
    y: Placed,
) -> Result<(), Error> {
    const OP: &str = "linear.glu";
    let entry = dtype_dispatch!(OP, packed.dtype, { Bf16 => "linear_glu_swiglu_clamp_bf16" });
    let cut = halves(OP, *packed, intermediate, *y)?;
    ctx.fire(
        Fire::at(GLU, entry).apply(cut.grid),
        &[
            cut.packed.arg(),
            cut.y.arg_mut(),
            cut.intermediate.arg(),
            limit.arg(),
            packed.at.arg(),
            y.at.arg(),
        ],
    )
}

pub fn swiglu_clamp_alpha(
    ctx: &Ctx<'_>,
    packed: Placed,
    intermediate: u32,
    limit: f32,
    alpha: f32,
    y: Placed,
) -> Result<(), Error> {
    const OP: &str = "linear.glu";
    let entry = dtype_dispatch!(OP, packed.dtype, { Bf16 => "linear_glu_swiglu_clamp_alpha_bf16" });
    let cut = halves(OP, *packed, intermediate, *y)?;
    ctx.fire(
        Fire::at(GLU, entry).apply(cut.grid),
        &[
            cut.packed.arg(),
            cut.y.arg_mut(),
            cut.intermediate.arg(),
            limit.arg(),
            alpha.arg(),
            packed.at.arg(),
            y.at.arg(),
        ],
    )
}

pub fn swiglu_clamp_split(
    ctx: &Ctx<'_>,
    gate: Placed,
    up: Placed,
    limit: f32,
    y: Placed,
) -> Result<(), Error> {
    const OP: &str = "linear.glu";
    let entry = dtype_dispatch!(OP, gate.dtype, { Bf16 => "linear_glu_swiglu_clamp_split_bf16" });
    let (grid, n) = split_grid(OP, *gate, *up, *y)?;
    ctx.fire(
        Fire::at(GLU, entry).apply(grid),
        &[
            gate.arg(),
            up.arg(),
            y.arg_mut(),
            limit.arg(),
            n.arg(),
            gate.at.arg(),
            up.at.arg(),
            y.at.arg(),
        ],
    )
}

/// [`swiglu_clamp_alpha`] over a gate and an up plane held apart.
pub fn swiglu_clamp_alpha_split(
    ctx: &Ctx<'_>,
    gate: Placed,
    up: Placed,
    limit: f32,
    alpha: f32,
    y: Placed,
) -> Result<(), Error> {
    const OP: &str = "linear.glu";
    let entry =
        dtype_dispatch!(OP, gate.dtype, { Bf16 => "linear_glu_swiglu_clamp_alpha_split_bf16" });
    let (grid, n) = split_grid(OP, *gate, *up, *y)?;
    ctx.fire(
        Fire::at(GLU, entry).apply(grid),
        &[
            gate.arg(),
            up.arg(),
            y.arg_mut(),
            limit.arg(),
            alpha.arg(),
            n.arg(),
            gate.at.arg(),
            up.at.arg(),
            y.at.arg(),
        ],
    )
}

/// [`situ`] over a gate and an up plane held apart.
pub fn situ_split(
    ctx: &Ctx<'_>,
    gate: Placed,
    up: Placed,
    beta: f32,
    up_cap: Option<f32>,
    y: Placed,
) -> Result<(), Error> {
    const OP: &str = "linear.glu";
    if beta == 0.0 {
        return Err(refuse(OP, "beta is zero, and the gate divides by it"));
    }
    let entry = dtype_dispatch!(OP, gate.dtype, { Bf16 => "linear_glu_situ_split_bf16" });
    let (grid, n) = split_grid(OP, *gate, *up, *y)?;
    ctx.fire(
        Fire::at(GLU, entry).apply(grid),
        &[
            gate.arg(),
            up.arg(),
            y.arg_mut(),
            beta.arg(),
            up_cap.unwrap_or(0.0).arg(),
            n.arg(),
            gate.at.arg(),
            up.at.arg(),
            y.at.arg(),
        ],
    )
}

pub fn geglu_tanh(ctx: &Ctx<'_>, gate: Placed, up: Placed, y: Placed) -> Result<(), Error> {
    const OP: &str = "linear.glu";
    let entry = dtype_dispatch!(OP, gate.dtype, { Bf16 => "linear_glu_geglu_tanh_bf16" });
    let (grid, n) = split_grid(OP, *gate, *up, *y)?;
    ctx.fire(
        Fire::at(GLU, entry).apply(grid),
        &[
            gate.arg(),
            up.arg(),
            y.arg_mut(),
            n.arg(),
            gate.at.arg(),
            up.at.arg(),
            y.at.arg(),
        ],
    )
}

pub fn gelu_tanh(ctx: &Ctx<'_>, x: Placed, y: Placed) -> Result<(), Error> {
    const OP: &str = "linear.gelu_tanh";
    let entry = dtype_dispatch!(OP, x.dtype, { Bf16 => "linear_glu_gelu_tanh_bf16" });
    let lanes = elementwise(OP, x.width, x.rows)?;
    ctx.fire(
        Fire::at(GLU, entry).apply(flat_grid(lanes[0] / 2 + 1)),
        &[x.arg(), y.arg_mut(), lanes[0].arg(), x.at.arg(), y.at.arg()],
    )
}

pub fn geglu_tanh_packed(
    ctx: &Ctx<'_>,
    packed: Placed,
    intermediate: u32,
    y: Placed,
) -> Result<(), Error> {
    const OP: &str = "linear.glu";
    let entry = dtype_dispatch!(OP, packed.dtype, { Bf16 => "linear_glu_geglu_tanh_packed_bf16" });
    let cut = halves(OP, *packed, intermediate, *y)?;
    ctx.fire(
        Fire::at(GLU, entry).apply(cut.grid),
        &[
            cut.packed.arg(),
            cut.y.arg_mut(),
            cut.intermediate.arg(),
            packed.at.arg(),
            y.at.arg(),
        ],
    )
}

pub fn situ(
    ctx: &Ctx<'_>,
    packed: Placed,
    intermediate: u32,
    beta: f32,
    up_cap: Option<f32>,
    y: Placed,
) -> Result<(), Error> {
    const OP: &str = "linear.glu";
    if beta == 0.0 {
        return Err(refuse(OP, "beta is zero, and the gate divides by it"));
    }
    let entry = dtype_dispatch!(OP, packed.dtype, { Bf16 => "linear_glu_situ_bf16" });
    let cut = halves(OP, *packed, intermediate, *y)?;
    ctx.fire(
        Fire::at(GLU, entry).apply(cut.grid),
        &[
            cut.packed.arg(),
            cut.y.arg_mut(),
            cut.intermediate.arg(),
            beta.arg(),
            up_cap.unwrap_or(0.0).arg(),
            packed.at.arg(),
            y.at.arg(),
        ],
    )
}
