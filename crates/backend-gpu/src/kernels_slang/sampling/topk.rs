//! `sampling.top_k` from `kernels/sampling/topk.slang`: each row's `k`
//! largest values and their columns, one workgroup a row.

use dtype::Dtype;

use crate::kernels_slang::encode::{Arg, Ctx, Fire, dtype_dispatch, nonzero, refuse};
use crate::kernels_slang::error::Error;
use crate::kernels_slang::sampling::fold;
use crate::kernels_slang::tensor::Placed;

const TOPK: &str = "sampling/topk.slang";

/// The workgroup width every instantiation is built at.
const GROUP: u32 = 256;

/// The most values a row an invocation keeps (`MOST` in the shader).
const MOST: u32 = 16;

/// `values[r]` and `indices[r]`: the `k` largest of `x[r]` and their columns,
/// best first, the earlier column of two equal, NaNs skipped, a slot past the
/// row's values 0 at column 0.
pub fn top_k(
    ctx: &Ctx<'_>,
    x: impl Into<Placed>,
    k: u32,
    values: impl Into<Placed>,
    indices: impl Into<Placed>,
) -> Result<(), Error> {
    const OP: &str = "sampling.top_k";
    let (x, values, indices): (Placed, Placed, Placed) = (x.into(), values.into(), indices.into());
    let entry = dtype_dispatch!(OP, x.dtype, {
        Bf16 => "sampling_topk_bf16",
        F32 => "sampling_topk_f32",
    });
    let rows = nonzero(OP, "rows", x.rows)?;
    nonzero(OP, "width", x.width)?;
    if nonzero(OP, "k", k)? > MOST {
        return Err(refuse(OP, format!("k is {k}, above the {MOST} it keeps")));
    }
    for (what, t, dtype) in [
        ("values", values, Dtype::F32),
        ("indices", indices, Dtype::I32),
    ] {
        if t.rows != rows || t.width != k || t.dtype != dtype {
            return Err(refuse(
                OP,
                format!("the {what} plane is not [{rows}, {k}] {dtype}"),
            ));
        }
    }
    ctx.fire(
        Fire::at(TOPK, entry).apply(fold(rows, GROUP)),
        &[
            x.arg(),
            values.arg_mut(),
            indices.arg_mut(),
            x.width.arg(),
            k.arg(),
            rows.arg(),
            x.at.arg(),
            values.at.arg(),
            indices.at.arg(),
        ],
    )
}
