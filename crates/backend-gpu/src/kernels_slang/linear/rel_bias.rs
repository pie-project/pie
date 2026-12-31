//! The relative-position bias (`linear.rel_bias`) from
//! `kernels/linear/rel_bias.slang`.

use dtype::Dtype;

use crate::kernels_slang::encode::{Arg, Ctx, Fire, Grid, dtype_dispatch, nonzero, refuse, stated};
use crate::kernels_slang::error::Error;
use crate::kernels_slang::tensor::{Placed, Tensor};

const GROUP: u32 = 128;

/// The relative features a head a lane holds a bank column of.
const REL_D_MAX: u32 = 32;

/// Each row's bias of `heads` heads over `extent` distances: its `d_rel`
/// features a head against the `[d_rel, extent]` bank `w`.
pub fn rel_bias(
    ctx: &Ctx<'_>,
    x: impl Into<Placed>,
    w: Tensor,
    heads: u32,
    d_rel: u32,
    extent: u32,
    y: impl Into<Placed>,
) -> Result<(), Error> {
    const OP: &str = "linear.rel_bias";
    let (x, y): (Placed, Placed) = (x.into(), y.into());
    let entry = dtype_dispatch!(OP, x.dtype, { Bf16 => "linear_rel_bias_bf16" });
    let rows = nonzero(OP, "rows", x.rows)?;
    nonzero(OP, "the bank's extent", extent)?;
    nonzero(OP, "the relative features a head", d_rel)?;
    if d_rel > REL_D_MAX {
        return Err(refuse(
            OP,
            format!(
                "a head's {d_rel} relative features are more than the {REL_D_MAX} a lane holds a \
                 bank column of"
            ),
        ));
    }
    if w.dtype != Dtype::Bf16
        || y.dtype != Dtype::F32
        || x.width != heads * d_rel
        || y.width != heads * extent
    {
        return Err(refuse(
            OP,
            format!(
                "{heads} heads of {d_rel} features and {extent} distances do not lay a {}-wide \
                 row, a {:?} bank and a {}-wide {:?} bias",
                x.width, w.dtype, y.width, y.dtype
            ),
        ));
    }
    ctx.fire(
        Fire::at("linear/rel_bias.slang", entry).apply(Grid::of([extent, rows, 1], [GROUP, 1, 1])),
        &[
            x.arg(),
            w.arg(),
            y.arg_mut(),
            stated(OP, heads)?.arg(),
            stated(OP, d_rel)?.arg(),
            stated(OP, extent)?.arg(),
            stated(OP, rows)?.arg(),
            x.at.arg(),
            y.at.arg(),
        ],
    )
}
