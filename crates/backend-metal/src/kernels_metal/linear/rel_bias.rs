//! The relative-position bias of Inkling's attention (`linear.rel_bias`).

use crate::kernels_metal::encode::{Arg, Ctx, Fire, Grid, dtype_dispatch, nonzero, refuse, stated};
use crate::kernels_metal::error::Error;
use crate::kernels_metal::tensor::Tensor;
use dtype::Dtype;

/// The most relative features a head the kernel holds a bank column of in
/// registers (`rel_bias.metal`'s `REL_D_MAX`; `linear.poem` refuses past it).
pub const REL_D_MAX: u32 = 32;

/// `rel_bias.metal`'s `rel_d` constant's index, past the kv layout's
/// (`kv_page.h`) and the routed qmv's.
const REL_FC_D: u32 = 13;

/// `y[row, h, d] = Σ_j x[row, h, j] · w[j, d]` in f32: each row's `heads`
/// runs of `d_rel` relative features against the `[d_rel, extent]` bank.
pub fn rel_bias(
    ctx: &Ctx<'_>,
    x: Tensor,
    w: Tensor,
    heads: u32,
    d_rel: u32,
    extent: u32,
    y: Tensor,
) -> Result<(), Error> {
    const OP: &str = "linear.rel_bias";
    let entry = dtype_dispatch!(OP, x.dtype, { Bf16 => "rel_bias_bfloat16" });
    if w.dtype != x.dtype {
        return Err(Error::DtypeUnsupported {
            op: OP,
            dtype: w.dtype,
        });
    }
    let rows = nonzero(OP, "rows", x.rows)?;
    nonzero(OP, "the bank's extent", extent)?;
    nonzero(OP, "the relative features a head", d_rel)?;
    if d_rel > REL_D_MAX {
        return Err(refuse(
            OP,
            format!(
                "a head's {d_rel} relative features are more than the {REL_D_MAX} the kernel \
                 holds a bank column of in registers"
            ),
        ));
    }
    debug_assert!(
        x.width == heads * d_rel && y.width == heads * extent && y.dtype == Dtype::F32,
        "`{OP}` reads `heads * d_rel` features a row and lands `heads * extent` f32 biases"
    );
    let group = extent.min(256);
    ctx.fire(
        Fire::at("linear/rel_bias.metal", entry)
            .function_constants(crate::plugins::intern_constants(&[(
                REL_FC_D,
                poem_ir::ConstantValue::U32(d_rel),
            )]))
            .apply(Grid::of([extent, rows, 1], [group, 1, 1])),
        &[
            x.arg(),
            w.arg(),
            y.arg_mut(),
            stated(OP, heads)?.arg(),
            stated(OP, extent)?.arg(),
        ],
    )
}
